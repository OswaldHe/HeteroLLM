#!/usr/bin/env python3
"""Settled idle power of the installed devices, for the explorer's energy model.

The profiling runs read idle power for 2 s at their start, which reads high when
the device just finished another workload. This waits, then takes the lowest of
several windows, and writes {"dense": W, "df": W, ...} to profiles/measured/
idle.<system>.json (tools/report.py uses it for every workload of that system).

  python tools/measure_idle.py --devices dense=hip [--settle 30]
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))
import heterollm as hl  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--devices", default="dense=hip")
    ap.add_argument("--settle", type=float, default=30.0, help="seconds to wait before measuring")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    dev = dict(kv.split("=", 1) for kv in args.devices.split(","))
    system = hl.init_devices(**dev)
    meter = hl.power_meter()
    if not meter.sources:
        sys.exit("no power telemetry for the installed devices")
    time.sleep(args.settle)
    idle = meter.idle(5.0, windows=4)
    out = args.out or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python", "heterollm", "profiles",
                                   "measured", f"idle.{system.replace('+emulated', '').replace('+', '_')}.json")
    data = {"idle_w": idle, "settle_s": args.settle, "system": system, "date": time.strftime("%Y-%m-%d %H:%M")}
    with open(out, "w") as f:
        json.dump(data, f, indent=1)
    print(json.dumps(data))


if __name__ == "__main__":
    main()
