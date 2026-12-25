import argparse
import sys
import time
from pathlib import Path

import numpy as np

from .recording import RecordingError
from .replay import ReplayError
from .session import SessionError


def describe(path):
    path = Path(path)
    if path.suffix.lower() == ".nwb":
        from .session import open_session

        with open_session(path) as session:
            lines = [f"{path.name}: NWB session", f"  {session.description}" if session.description else None]
            spikes = session.spikes
            if spikes is not None:
                lines.append(f"  spikes: {len(spikes.units)} units, {spikes.count:,} spikes, "
                             f"tick {float(spikes.resolution) * 1000:g} ms")
            for name, signal in session.signals.items():
                timing = f"{signal.rate:g} Hz" if signal.rate else "irregular"
                lines.append(f"  signal {name}: {len(signal.columns)} columns, {signal.n_samples:,} samples, {timing}")
            if session.trials:
                lines.append(f"  trials: {len(next(iter(session.trials.values())))}, "
                             f"columns {', '.join(session.trials)}")
            issues = session.issues
    else:
        from .recording import open_recording

        recording = open_recording(path)
        kinds = {}
        for channel in recording.channels:
            kinds[channel.type] = kinds.get(channel.type, 0) + 1
        lines = [f"{path.name}: {', '.join(f'{n} {k}' for k, n in kinds.items())} channels, "
                 f"{recording.sampling_rate:g} Hz, {recording.duration:.1f} s",
                 f"  events: {len(recording.events)}"
                 + (f" ({', '.join(sorted({e.label for e in recording.events})[:8])})" if recording.events else ""),
                 f"  reference: {recording.reference or 'unknown'}, line frequency: "
                 f"{recording.line_frequency or 'unknown'}"]
        issues = recording.issues
    lines.append("  issues: none" if not issues else "  issues:")
    lines += [f"    - {issue}" for issue in issues]
    return [line for line in lines if line]


def replay(args):
    from .network import NetworkFaults

    path = Path(args.path)
    if path.suffix.lower() == ".nwb":
        from .session import open_session
        from .session_replay import SessionReplay

        with open_session(path) as session:
            options = dict(signals=args.signals, speed=args.speed, start=args.start, stop=args.stop,
                           name=args.name, events=not args.no_events)
            network = None
            if args.loss:
                probe = SessionReplay(session, **options)
                network = NetworkFaults(1.0 / probe.period_seconds, probe.n_periods, loss=args.loss,
                                        burst=args.burst, packet=1, seed=args.seed)
            run(SessionReplay(session, network=network, **options), f"{args.name}-spikes", args.wait)
    else:
        from .recording import open_recording
        from .replay import Replay

        recording = open_recording(path)
        network = None
        if args.loss:
            network = NetworkFaults(recording.sampling_rate, recording.n_samples, loss=args.loss,
                                    burst=args.burst, seed=args.seed)
        run(Replay(recording, speed=args.speed, name=args.name, events=not args.no_events, network=network),
            args.name, args.wait)


def run(sender, stream, wait):
    print(f"streaming as {stream}; waiting up to {wait:g} s for a receiver (Ctrl-C to stop)", flush=True)
    sender.start(wait_for_receiver=wait)
    announced = False
    try:
        while sender.state in ("ready", "waiting", "running", "paused"):
            if sender.state == "running" and not announced:
                print("receiver connected, streaming", flush=True)
                announced = True
            time.sleep(0.2)
    except KeyboardInterrupt:
        sender.stop()
        if sender.state in ("ready", "waiting"):
            print("stopped before a receiver connected")
            return
    sender._thread.join(5.0)
    if sender.error is not None:
        raise sender.error
    print(f"done: {sender.state}")


class Watch:
    def __init__(self, info, inlet):
        self.name, self.kind, self.inlet = info.name, info.stype, inlet
        self.rate = info.sfreq
        desc = inlet.get_sinfo().desc
        period = desc.child_value("period_ticks") if self.kind == "Spikes" else ""
        self.period = int(period) if period else None
        self.watermark = None
        self.offset = inlet.time_correction(timeout=2.0)
        self.rows = self.spikes = self.gaps = self.total = 0
        self.delays = []
        self.last = None

    def pull(self, now):
        rows, stamps = self.inlet.pull_chunk(timeout=0.0)
        if not len(stamps):
            return
        self.last = now
        self.delays.extend(now - (np.asarray(stamps) + self.offset))
        self.rows += len(stamps)
        if self.kind == "Spikes":
            rows = np.asarray(rows)
            marks = rows[rows[:, 0] == -1, 1].astype(np.int64)
            self.spikes += int(np.sum(rows[:, 0] != -1))
            for mark in marks:
                if self.watermark is not None and mark - self.watermark > self.period:
                    self.gaps += 1
                self.watermark = mark if self.watermark is None else max(self.watermark, mark)

    def line(self, seconds):
        self.total += self.rows
        delay = f"delay median {np.median(self.delays) * 1000:.1f} ms" if self.delays else "no data"
        if self.kind == "Spikes":
            body = f"{self.spikes / seconds:,.0f} spikes/s, gaps so far {self.gaps}"
        elif self.kind == "Markers":
            body = f"{self.rows} events"
        else:
            body = f"{self.rows / seconds:,.1f} samples/s (nominal {self.rate:g})"
        self.rows = self.spikes = 0
        self.delays = []
        return f"{self.name}: {body}, {delay}"


def monitor(prefix="NeuroMirror", seconds=None, idle=3.0, timeout=10.0, out=print):
    from mne_lsl.lsl import StreamInlet, local_clock, resolve_streams

    found, began = [], local_clock()
    while not found and local_clock() - began < timeout:
        found = [i for i in resolve_streams(timeout=1.0)
                 if i.name.startswith(prefix) and i.source_id.startswith("neuromirror:")]
    if not found:
        raise TimeoutError(f"no NeuroMirror streams starting with '{prefix}' found within {timeout} s")
    watches = []
    for info in found:
        inlet = StreamInlet(info)
        inlet.open_stream(timeout=timeout)
        watches.append(Watch(info, inlet))
    out("watching " + ", ".join(f"{w.name} ({w.kind})" for w in watches))
    began = tick = local_clock()
    try:
        while seconds is None or local_clock() - began < seconds:
            now = local_clock()
            for w in watches:
                w.pull(now)
            if now - tick >= 1.0:
                for w in watches:
                    out(w.line(now - tick))
                tick = now
                seen = [w.last for w in watches if w.last is not None]
                if seen and now - max(seen) > idle:
                    break
            time.sleep(0.005)
    except KeyboardInterrupt:
        pass
    for w in watches:
        del w.inlet
    return {w.name: {"rows": w.total + w.rows, "gaps": w.gaps} for w in watches}


def decode(args):
    from .live_decoder import LiveDecoder
    from .session import open_session

    with open_session(args.path) as session:
        print(f"fitting on {Path(args.path).name}...", flush=True)
        decoder = LiveDecoder(session, target=args.target, model=args.model, hardened=args.hardened,
                              fit_until=args.fit_until)
    print(decoder.describe(), flush=True)
    print(f"waiting up to {args.wait:g} s for {args.name}-spikes (Ctrl-C to stop)", flush=True)
    try:
        totals = decoder.stream(args.name, wait=args.wait, log=lambda line: print(line, flush=True))
    except KeyboardInterrupt:
        return
    print(f"done: {totals['bins']:,} bins decoded, {totals['incomplete']} incomplete, "
          f"{totals['gaps']} lost-packet gaps, {totals['late']} late spikes")


def serve_view(args):
    from .view import serve

    hub, server = serve(args.name, args.port)
    url = f"http://127.0.0.1:{args.port}/"
    print(f"live view at {url} (Ctrl-C to stop)", flush=True)
    if args.open:
        import webbrowser

        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        hub.stop()
        server.server_close()


def simulate(args):
    from . import mc_rtt
    from .realtime import quiet_gc
    from .server import GRIDS, create_app, mc_rtt_calibrations, mc_rtt_recording

    path = Path(args.data) if args.data else mc_rtt.PATH
    if not path.exists():
        raise OSError(f"{path} not found; MC_RTT comes from https://dandiarchive.org/dandiset/000129")
    if not GRIDS[0] <= args.grid <= GRIDS[1]:
        raise ValueError(f"--grid must be between {GRIDS[0]} and {GRIDS[1]}")
    if args.hardened and args.decoder == "kalman refit":
        raise ValueError("kalman refit has no hardened version")
    if args.replay and args.decoder == "kalman refit":
        raise ValueError("a replay decodes with wiener or kalman")
    if args.replay and args.adapting:
        raise ValueError("a replay has no simulated user to adapt")
    import uvicorn

    print("fitting the encoding model and calibrating the decoders...", flush=True)
    app = create_app(mc_rtt_calibrations(path), seed=args.seed, grid=args.grid, decoder=args.decoder,
                     hardened=args.hardened, paused=args.paused, realtime=True, make_recording=mc_rtt_recording(path),
                     mode="replay" if args.replay else "simulate", adapting=args.adapting)
    print(f"serving ws://127.0.0.1:{args.port}/live (Ctrl+C to stop)", flush=True)
    with quiet_gc():
        uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="neuromirror", description="Check, replay and watch recordings as live streams.")
    commands = parser.add_subparsers(dest="command", required=True)
    info = commands.add_parser("info", help="check a recording and list its issues")
    info.add_argument("path")
    play = commands.add_parser("replay", help="stream a recording over LSL")
    play.add_argument("path")
    play.add_argument("--speed", type=float, default=1.0)
    play.add_argument("--name", default="NeuroMirror")
    play.add_argument("--no-events", action="store_true")
    play.add_argument("--loss", type=float, default=0.0, help="fraction of packets lost, e.g. 0.05")
    play.add_argument("--burst", type=float, default=0.05, help="mean loss burst in seconds")
    play.add_argument("--seed", type=int, default=0)
    play.add_argument("--wait", type=float, default=600.0, help="seconds to wait for a receiver")
    play.add_argument("--signals", nargs="*", default=[], help="NWB only: behavior signals to stream too")
    play.add_argument("--start", type=float, default=0.0, help="NWB only: start time in seconds")
    play.add_argument("--stop", type=float, default=None, help="NWB only: stop time in seconds")
    dec = commands.add_parser("decode", help="fit a decoder on part of an NWB file and decode its live replay")
    dec.add_argument("path")
    dec.add_argument("--model", choices=["wiener", "kalman"], default="wiener")
    dec.add_argument("--hardened", action="store_true", help="add the running normalizer, silence guard and gap handling")
    dec.add_argument("--target", default="hand_vel", help="behavior signal to decode")
    dec.add_argument("--fit-until", type=float, default=None,
                     help="fit on the recording up to this many seconds (default: first two thirds)")
    dec.add_argument("--name", default="NeuroMirror")
    dec.add_argument("--wait", type=float, default=600.0, help="seconds to wait for the spike stream")
    view = commands.add_parser("view",help="open a live view of NeuroMirror streams in the browser")
    view.add_argument("--name", default="", help="only streams whose name starts with this")
    view.add_argument("--port", type=int, default=8765)
    view.add_argument("--open", action="store_true", help="open the page in the default browser")
    sim = commands.add_parser("simulate", help="run the closed-loop simulator live for the browser")
    sim.add_argument("--data", default=None, help="the MC_RTT NWB file (default: data/raw/dandi/000129/...)")
    sim.add_argument("--seed", type=int, default=0)
    sim.add_argument("--grid", type=int, default=4, help="squares per side")
    sim.add_argument("--decoder", choices=["wiener", "kalman", "kalman refit"], default="wiener")
    sim.add_argument("--hardened", action="store_true")
    sim.add_argument("--paused", action="store_true", help="start paused")
    sim.add_argument("--replay", action="store_true", help="start by replaying the last third of the recording")
    sim.add_argument("--adapting", action="store_true", help="the simulated user learns how the decoder behaves")
    sim.add_argument("--port", type=int, default=8770)
    watch = commands.add_parser("monitor", help="watch NeuroMirror streams live")
    watch.add_argument("--name", default="NeuroMirror", help="stream name prefix")
    watch.add_argument("--seconds", type=float, default=None)
    args = parser.parse_args(argv)
    try:
        if args.command == "info":
            print("\n".join(describe(args.path)))
        elif args.command == "replay":
            replay(args)
        elif args.command == "decode":
            decode(args)
        elif args.command == "view":
            serve_view(args)
        elif args.command == "simulate":
            simulate(args)
        else:
            monitor(args.name, args.seconds)
    except (OSError, ValueError, TimeoutError, RecordingError, SessionError, ReplayError) as error:
        print(f"neuromirror: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
