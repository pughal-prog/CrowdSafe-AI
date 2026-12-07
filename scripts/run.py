"""Start CrowdSafe AI: video analysis + dashboard at http://localhost:8000

    python scripts/run.py --config configs/demo.yaml
    python scripts/run.py --config configs/default.yaml --source rtsp://user:pass@192.168.1.20:554/stream1
    python scripts/run.py --source 0            # laptop webcam

Headless check (no web server, prints a summary):
    python scripts/run.py --config configs/demo.yaml --headless --seconds 30
"""
import argparse
import json

import _common  # noqa: F401

from crowdsafe.config import load_config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--source", help="override video source (file, RTSP URL or webcam index)")
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--seconds", type=float, default=30, help="headless: seconds of video to analyse")
    ap.add_argument("--host")
    ap.add_argument("--port", type=int)
    args = ap.parse_args()
    cfg = load_config(args.config)

    if args.headless:
        from crowdsafe.pipeline.monitor import Monitor

        m = Monitor(cfg)
        m.run(source=args.source, max_seconds=args.seconds, realtime=False)
        snap = m.snapshot()
        for z in snap["zones"]:
            print(f"{z['name']:>16}: {z['count']:6.1f} people  {z['density']:.2f}/m2  {z['level']:<8}  "
                  f"forecast peak {z['forecast_peak']:.2f} ({z['forecast_level']}, {z['forecast_method']})")
        print(f"frames analysed: {m.n}   alerts/clears: {len(snap['events'])}")
        for e in reversed(snap["events"]):
            print(f"  t={e['time']:6.1f}s  {e['type']:<7} {e['message']}")
        if snap.get("classifier"):
            print("classifier:", json.dumps(snap["classifier"]["probs"]))
        m.close()
        return

    import uvicorn

    from crowdsafe.api.server import create_app

    app = create_app(cfg, source=args.source)
    host = args.host or cfg["server"]["host"]
    port = args.port or cfg["server"]["port"]
    print(f"\n  CrowdSafe AI dashboard: http://localhost:{port}\n")
    uvicorn.run(app, host=host, port=port, log_level="warning")


if __name__ == "__main__":
    main()
