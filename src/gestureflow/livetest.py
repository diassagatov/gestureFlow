"""Guided live test - the concept's success metric (">90% over 30 triggers per gesture").

    run.bat livetest                     # 30 prompts per gesture + 3 min free talk
    run.bat livetest --per-gesture 10 --talk-seconds 120

Phase 1: the app asks for a random command; you show it. A trial is correct if
the *right* command fires within the time limit; any other command is an error.
Phase 2: talk and gesture naturally without showing commands; every fired
command is a false trigger. No keys are sent. Results: reports/live_test.json
"""
from __future__ import annotations

import argparse
import json
import random
import time
from datetime import datetime

import cv2
import numpy as np

from .config import COMMAND_CLASSES, load_config
from .keys import parse_commands
from .landmarks import draw_hand
from .pipeline import GesturePipeline, load_best
from .trigger import TriggerConfig

HINT = {"one": "1 finger up", "peace": "V sign", "ok": "OK sign", "rock": "rock sign"}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-gesture", type=int, default=30)
    ap.add_argument("--timeout", type=float, default=4.0)
    ap.add_argument("--talk-seconds", type=float, default=180)
    args = ap.parse_args(argv)

    cfg = load_config()
    model, meta = load_best(cfg.resolve(cfg.app["model"]))
    cmds = parse_commands(cfg.commands)
    pipe = GesturePipeline(model, TriggerConfig.from_dict(cfg.trigger))
    cap = cv2.VideoCapture(cfg.camera.get("index", 0), cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.camera.get("width", 1280))
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.camera.get("height", 720))
    t0 = time.perf_counter()

    def step(banner, color=(255, 255, 255), sub=""):
        ok, frame = cap.read()
        if not ok:
            return None, False
        frame = cv2.flip(frame, 1)
        res = pipe.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), time.perf_counter() - t0)
        if res.hand is not None:
            draw_hand(frame, res.hand.pixels)
        cv2.rectangle(frame, (0, 0), (frame.shape[1], 90), (20, 20, 20), -1)
        cv2.putText(frame, banner, (12, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2, cv2.LINE_AA)
        cv2.putText(frame, sub, (12, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1, cv2.LINE_AA)
        cv2.imshow("GestureFlow - live test", frame)
        quit_ = (cv2.waitKey(1) & 0xFF) == ord("q")
        return res, quit_

    def wait(seconds, banner, sub=""):
        end = time.perf_counter() + seconds
        while time.perf_counter() < end:
            _, q = step(banner, (180, 180, 180), sub)
            if q:
                raise KeyboardInterrupt

    prompts = [g for g in COMMAND_CLASSES for _ in range(args.per_gesture)]
    random.shuffle(prompts)
    trials = []
    try:
        wait(5, "Live test starts in 5 s", "Show each requested gesture until it fires, then lower your hand. Q = abort")
        for i, g in enumerate(prompts):
            wait(1.2, "Lower your hand...", f"trial {i + 1}/{len(prompts)}")
            pipe.trigger.reset()
            start = time.perf_counter()
            fired, latency = None, None
            while time.perf_counter() - start < args.timeout:
                res, q = step(f"SHOW: {cmds[g].name.upper()}  ({HINT[g]})", (0, 220, 255),
                              f"trial {i + 1}/{len(prompts)}  {args.timeout - (time.perf_counter() - start):.1f}s")
                if q:
                    raise KeyboardInterrupt
                if res and res.status.fired:
                    fired, latency = res.status.fired, time.perf_counter() - start
                    break
            trials.append({"expected": g, "fired": fired, "latency_s": latency})
        wait(3, "Phase 2: talk naturally for %d s" % args.talk_seconds, "Gesture as you would while presenting, but do NOT show commands")
        false_triggers = []
        pipe.trigger.reset()
        start = time.perf_counter()
        while time.perf_counter() - start < args.talk_seconds:
            res, q = step(f"TALK NATURALLY  {args.talk_seconds - (time.perf_counter() - start):.0f}s left",
                          (0, 255, 0), f"false triggers so far: {len(false_triggers)}")
            if q:
                break
            if res and res.status.fired:
                false_triggers.append({"t": time.perf_counter() - start, "fired": res.status.fired})
        talk_s = time.perf_counter() - start
    except KeyboardInterrupt:
        false_triggers, talk_s = [], 0.0
    finally:
        cap.release(); cv2.destroyAllWindows(); pipe.close()

    if not trials:
        print("aborted, nothing saved"); return
    per = {}
    for g in COMMAND_CLASSES:
        t = [x for x in trials if x["expected"] == g]
        if t:
            lat = [x["latency_s"] for x in t if x["fired"] == g]
            per[g] = {"trials": len(t), "correct": sum(x["fired"] == g for x in t),
                      "wrong_command": sum(x["fired"] not in (None, g) for x in t),
                      "missed": sum(x["fired"] is None for x in t),
                      "accuracy": sum(x["fired"] == g for x in t) / len(t),
                      "mean_latency_s": float(np.mean(lat)) if lat else None}
    out = {
        "date": datetime.now().isoformat(timespec="seconds"),
        "model": meta.get("model"),
        "trigger": cfg.trigger,
        "overall_accuracy": sum(x["fired"] == x["expected"] for x in trials) / len(trials),
        "per_gesture": per,
        "talk_seconds": talk_s,
        "false_triggers": len(false_triggers),
        "false_triggers_per_min": len(false_triggers) / (talk_s / 60) if talk_s > 0 else None,
        "trials": trials,
        "false_trigger_events": false_triggers,
    }
    path = cfg.reports_dir / "live_test.json"
    path.write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items() if k not in ("trials", "false_trigger_events")}, indent=2))
    print("saved", path, "- re-run run.bat report to include it in the report and slides")


if __name__ == "__main__":
    main()
