"""GestureFlow desktop app: control PowerPoint / Google Slides / PDF viewers with hand gestures.

    python -m gestureflow.app            # live control
    python -m gestureflow.app --dry-run  # show what would fire, send no keys

Keys in the preview window:  P = pause/resume,  Q = quit
Global hotkey (works while PowerPoint is focused): Ctrl+Alt+P = pause/resume
"""
from __future__ import annotations

import argparse
import csv
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from .config import CLASSES, load_config
from .keys import KeySender, parse_commands
from .landmarks import draw_hand
from .pipeline import GesturePipeline, load_best
from .swipe import SwipeConfig
from .trigger import State, TriggerConfig

WIN = "GestureFlow"
EMOJI = {"one": "1 finger", "peace": "V sign", "ok": "OK", "rock": "rock", "other": "-"}
COLORS = {State.IDLE: (180, 180, 180), State.ARMING: (0, 200, 255),
          State.COOLDOWN: (0, 220, 0), State.LOCKED: (200, 120, 0)}


def draw_overlay(frame, res, commands, paused, fps, last_fired, model_name, swipe_threshold=0.18):
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (0, 0), (w, 92), (25, 25, 25), -1)
    st = res.status
    color = COLORS[st.state]
    if paused:
        text, color = "PAUSED  (P / Ctrl+Alt+P to resume)", (0, 0, 255)
    elif res.label is None:
        text = "no hand"
    else:
        text = f"{EMOJI.get(res.label, res.label)}  {res.confidence:.0%}"
    cv2.putText(frame, text, (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2, cv2.LINE_AA)
    cv2.putText(frame, f"{st.state.value}", (12, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)
    sw = res.swipe
    if sw is not None and sw.tracking and not paused and st.state != State.ARMING:
        # open palm seen: show how far it has travelled towards the swipe threshold
        x0, x1, ym = 160, w - 220, 67
        mid = (x0 + x1) // 2
        cv2.line(frame, (x0, ym), (x1, ym), (70, 70, 70), 6)
        end = int(mid + np.clip(sw.dx / max(swipe_threshold, 1e-6), -1, 1) * (x1 - x0) / 2)
        cv2.line(frame, (mid, ym), (end, ym), (255, 200, 0), 6)
        cv2.putText(frame, "palm: swipe", (mid - 45, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 200, 0), 1, cv2.LINE_AA)
    if st.state == State.ARMING and st.candidate in commands:
        x0, x1 = 160, w - 220
        cv2.rectangle(frame, (x0, 58), (x1, 76), (70, 70, 70), -1)
        cv2.rectangle(frame, (x0, 58), (x0 + int((x1 - x0) * st.progress), 76), color, -1)
        cv2.putText(frame, commands[st.candidate].name, (x0 + 6, 73), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (0, 0, 0), 1, cv2.LINE_AA)
    if last_fired and time.time() - last_fired[1] < 1.5:
        cv2.putText(frame, f"FIRED: {last_fired[0]}", (w - 330, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                    (0, 255, 0), 2, cv2.LINE_AA)
    cv2.putText(frame, f"{fps:4.1f} FPS  {res.infer_ms:4.1f} ms", (w - 210, 72), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (200, 200, 200), 1, cv2.LINE_AA)
    # legend
    y = h - 12
    if res.swipe is not None:
        cv2.putText(frame, "   palm <- / ->  swipe Next / Previous", (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 200, 0), 1, cv2.LINE_AA)
        y -= 20
    for g, cmd in reversed(list(commands.items())):
        cv2.putText(frame, f"{EMOJI[g]:>8} -> {cmd.name}", (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 255), 1, cv2.LINE_AA)
        y -= 20
    cv2.putText(frame, model_name, (w - 10 - 8 * len(model_name), h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                (160, 160, 160), 1, cv2.LINE_AA)
    if res.proba is not None:  # probability bars
        for i, c in enumerate(CLASSES):
            yy = 110 + i * 22
            cv2.rectangle(frame, (w - 160, yy), (w - 160 + int(140 * res.proba[i]), yy + 14), (0, 180, 255), -1)
            cv2.putText(frame, c, (w - 230, yy + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--dry-run", action="store_true", help="do not send keystrokes")
    ap.add_argument("--no-preview", action="store_true")
    ap.add_argument("--camera", type=int, default=None)
    ap.add_argument("--frame-log", default=None, help="CSV with per-frame probabilities and landmarks (diagnostics)")
    args = ap.parse_args(argv)
    frame_log = None
    if args.frame_log:
        frame_log_f = open(args.frame_log, "w", newline="", encoding="utf-8")
        frame_log = csv.writer(frame_log_f)
        frame_log.writerow(["t", "label", "conf", "state", *[f"p_{c}" for c in CLASSES], *[f"x{i}" for i in range(42)]])

    cfg = load_config(args.config)
    model, meta = load_best(cfg.resolve(cfg.app["model"]))
    model_name = meta.get("model", getattr(model, "name", "model"))
    commands = parse_commands(cfg.commands)
    sender = KeySender(dry_run=args.dry_run)
    swipe_cfg = SwipeConfig.from_dict(cfg.swipe)
    pipe = GesturePipeline(model, TriggerConfig.from_dict(cfg.trigger), swipe_cfg=swipe_cfg,
                           mirrored=cfg.app.get("mirror_preview", True))
    preview = cfg.app.get("preview", True) and not args.no_preview

    cam_idx = cfg.camera.get("index", 0) if args.camera is None else args.camera
    cap = cv2.VideoCapture(cam_idx, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.camera.get("width", 1280))
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.camera.get("height", 720))
    if not cap.isOpened():
        raise SystemExit(f"Cannot open camera {cam_idx}. Close other apps using it or set camera.index in config.yaml")

    state = {"paused": False}

    def toggle():
        state["paused"] = not state["paused"]
        pipe.reset()
        print("paused" if state["paused"] else "resumed")

    hotkeys = None
    try:
        from pynput import keyboard
        hotkeys = keyboard.GlobalHotKeys({"<ctrl>+<alt>+p": toggle})
        hotkeys.start()
    except Exception as e:  # pragma: no cover
        print("global hotkey unavailable:", e)

    log_path = cfg.resolve(cfg.app.get("log_file", "reports/live_log.csv"))
    log_path.parent.mkdir(parents=True, exist_ok=True)
    new_log = not log_path.exists()
    log_f = open(log_path, "a", newline="", encoding="utf-8")
    log = csv.writer(log_f)
    if new_log:
        log.writerow(["timestamp", "gesture", "command", "key", "confidence", "dry_run"])

    print(f"GestureFlow running with {model_name}. {'DRY RUN - ' if args.dry_run else ''}"
          f"Preview keys: P pause, Q quit. Global: Ctrl+Alt+P pause.")
    for g, c in commands.items():
        print(f"  {g:>6} -> {c.name} ({'+'.join((*c.modifiers, c.key))})")
    if swipe_cfg.enabled:
        for d in ("left", "right"):
            g = getattr(swipe_cfg, d)
            if g in commands:
                print(f"  open palm swipe {d:<5} -> {commands[g].name}")

    if preview:
        cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WIN, 640, 360)
        if cfg.app.get("topmost", True):
            cv2.setWindowProperty(WIN, cv2.WND_PROP_TOPMOST, 1)

    t_start = time.perf_counter()
    fps, last = 0.0, time.perf_counter()
    last_fired = None
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            if cfg.app.get("mirror_preview", True):
                frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            now = time.perf_counter()
            res = pipe.process(rgb, now - t_start)
            if frame_log is not None:
                feats = res.hand.features() if res.hand is not None else np.full(42, np.nan)
                probs = res.proba if res.proba is not None else np.full(len(CLASSES), np.nan)
                frame_log.writerow([f"{now - t_start:.3f}", res.label, f"{res.confidence:.3f}", res.status.state.value,
                                    *[f"{p:.3f}" for p in probs], *[f"{v:.4f}" for v in feats]])
            fired = None  # (command, source label for the log, confidence)
            if res.status.fired in commands:
                fired = (commands[res.status.fired], res.status.fired, f"{res.confidence:.3f}")
            elif res.swipe is not None and res.swipe.fired and res.swipe.command in commands:
                fired = (commands[res.swipe.command], f"swipe_{res.swipe.fired}", f"dx={res.swipe.dx:+.2f}")
            if fired and not state["paused"]:
                cmd, source, conf = fired
                sender.send(cmd)
                label = cmd.name + (" (swipe)" if source.startswith("swipe") else "")
                last_fired = (label, time.time())
                log.writerow([datetime.now().isoformat(timespec="milliseconds"), source, cmd.name,
                              cmd.key, conf, args.dry_run])
                log_f.flush()
                print(f"{datetime.now():%H:%M:%S}  {label}")
            dt = now - last
            last = now
            fps = 0.9 * fps + 0.1 * (1 / dt) if dt > 0 else fps
            if preview:
                if res.hand is not None:
                    draw_hand(frame, res.hand.pixels)
                draw_overlay(frame, res, commands, state["paused"], fps, last_fired, model_name,
                             swipe_cfg.min_distance)
                cv2.imshow(WIN, frame)
                k = cv2.waitKey(1) & 0xFF
                if k == ord("q"):  # not Esc: the app itself sends Esc for "End presentation"
                    break
                if k == ord("p"):
                    toggle()
                if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
                    break
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        cv2.destroyAllWindows()
        pipe.close()
        log_f.close()
        if hotkeys:
            hotkeys.stop()


if __name__ == "__main__":
    main()
