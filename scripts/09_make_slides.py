"""Final SIS slides in the visual style of the concept deck (called by 08_make_report.py)."""
from __future__ import annotations

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Emu, Pt

from _common import CFG, FIGURES, REPORTS

NAVY = RGBColor(0x0F, 0x17, 0x2A)
DARK2 = RGBColor(0x1E, 0x29, 0x3B)
BLUE = RGBColor(0x25, 0x63, 0xEB)
GREEN = RGBColor(0x10, 0xB9, 0x81)
AMBER_BG = RGBColor(0xFE, 0xF3, 0xC7)
AMBER_TX = RGBColor(0x92, 0x40, 0x0E)
INDIGO_BG = RGBColor(0xE0, 0xE7, 0xFF)
INDIGO_TX = RGBColor(0x37, 0x30, 0xA3)
GREEN_BG = RGBColor(0xD1, 0xFA, 0xE5)
GREEN_TX = RGBColor(0x06, 0x5F, 0x46)
RED_BG = RGBColor(0xFE, 0xE2, 0xE2)
RED_TX = RGBColor(0x99, 0x1B, 0x1B)
CARD = RGBColor(0xF8, 0xFA, 0xFC)
LINE = RGBColor(0xE2, 0xE8, 0xF0)
TEXT = RGBColor(0x33, 0x41, 0x55)
MUTED = RGBColor(0x64, 0x74, 0x8B)
LIGHT = RGBColor(0xCB, 0xD5, 0xE1)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

W, H = 12192000, 6858000
PX = W / 1280  # design in 1280x720 "pixels" like the concept export


def px(v):
    return Emu(int(v * PX))


class Deck:
    def __init__(self):
        self.prs = Presentation()
        self.prs.slide_width, self.prs.slide_height = W, H
        self.blank = self.prs.slide_layouts[6]
        self.n = 0

    # ---------------------------------------------------------- primitives
    def slide(self, dark=False):
        s = self.prs.slides.add_slide(self.blank)
        self.n += 1
        if dark:
            bg = s.background.fill
            bg.gradient()
            bg.gradient_angle = 135
            bg.gradient_stops[0].color.rgb = NAVY
            bg.gradient_stops[1].color.rgb = DARK2
        elif self.n > 1:
            self.text(s, 1180, 680, 70, 20, str(self.n), 10, MUTED, align=PP_ALIGN.RIGHT)
        return s

    def text(self, s, x, y, w, h, txt, size=14, color=TEXT, bold=False, align=PP_ALIGN.LEFT, font="Calibri"):
        tb = s.shapes.add_textbox(px(x), px(y), px(w), px(h))
        tf = tb.text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        parts = txt if isinstance(txt, list) else [txt]
        for i, part in enumerate(parts):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.alignment = align
            runs = part if isinstance(part, list) else [(part, bold)]
            for t, b in runs:
                r = p.add_run()
                r.text = t
                r.font.size = Pt(size)
                r.font.bold = b
                r.font.color.rgb = color
                r.font.name = font
            p.space_after = Pt(size * 0.35)
        return tb

    def rect(self, s, x, y, w, h, fill=CARD, line=LINE, radius=0.06, shape=MSO_SHAPE.ROUNDED_RECTANGLE):
        sh = s.shapes.add_shape(shape, px(x), px(y), px(w), px(h))
        sh.fill.solid(); sh.fill.fore_color.rgb = fill
        if line is None:
            sh.line.fill.background()
        else:
            sh.line.color.rgb = line; sh.line.width = Pt(0.75)
        if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
            sh.adjustments[0] = radius
        sh.shadow.inherit = False
        return sh

    def pill(self, s, x, y, label, bg=INDIGO_BG, fg=INDIGO_TX):
        w = 22 + 7.2 * len(label)
        sh = self.rect(s, x, y, w, 28, fill=bg, line=None, radius=0.5)
        tf = sh.text_frame
        tf.margin_left = tf.margin_right = 0
        p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
        r = p.add_run(); r.text = label; r.font.size = Pt(9); r.font.bold = True; r.font.color.rgb = fg; r.font.name = "Calibri"
        return sh

    def circle(self, s, x, y, d, label, fill=BLUE):
        sh = s.shapes.add_shape(MSO_SHAPE.OVAL, px(x), px(y), px(d), px(d))
        sh.fill.solid(); sh.fill.fore_color.rgb = fill; sh.line.fill.background()
        p = sh.text_frame.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
        r = p.add_run(); r.text = label; r.font.size = Pt(14); r.font.bold = True; r.font.color.rgb = WHITE
        return sh

    def title(self, s, t, section=None):
        if section:
            self.text(s, 64, 52, 600, 20, section.upper(), 10, BLUE, bold=True)
        self.text(s, 64, 78, 1150, 50, t, 28, NAVY, bold=True)

    def image(self, s, path, x, y, w=None, h=None):
        if not path or not path.exists():
            return None
        return s.shapes.add_picture(str(path), px(x), px(y), px(w) if w else None, px(h) if h else None)

    def card(self, s, x, y, w, h, tag, head, body, tag_colors=(INDIGO_BG, INDIGO_TX), body_size=13):
        self.rect(s, x, y, w, h)
        yy = y + 26
        if tag:
            self.pill(s, x + 28, yy, tag, *tag_colors); yy += 44
        self.text(s, x + 28, yy, w - 56, 30, head, 17, NAVY, bold=True)
        self.text(s, x + 28, yy + 36, w - 56, h - (yy - y) - 50, body, body_size, TEXT)

    def stat(self, s, x, y, w, value, label, color=BLUE):
        self.rect(s, x, y, w, 118)
        self.text(s, x + 20, y + 18, w - 40, 50, value, 30, color, bold=True)
        self.text(s, x + 20, y + 72, w - 40, 40, label, 11, MUTED)

    def notes(self, s, txt):
        s.notes_slide.notes_text_frame.text = txt

    def save(self, path):
        self.prs.save(str(path))


def build(D, abl):
    import pandas as pd

    d = Deck()
    S, best, L = D["summary"], D["best"], D["live"]
    lm = D["landmark"]
    rules = lm[lm.family == "rules"].iloc[0]
    br = lm[lm.model == best["model"]].iloc[0]
    img = D["image"]
    mp_ms = D["mp"].get("mediapipe_ms_median", float("nan"))
    ratio = rules.ftr / max(br.ftr, 1e-9)
    cnn_lat = img[img.family == "cnn-image"].latency_ms_median if not img.empty else None
    cnn_x = ((cnn_lat.min() / br.latency_ms_median, cnn_lat.max() / br.latency_ms_median)
             if cnn_lat is not None and len(cnn_lat) else (float("nan"), float("nan")))

    # 1 - title
    s = d.slide(dark=True)
    d.text(s, 64, 120, 700, 20, "SIS FINAL PRESENTATION", 11, RGBColor(0x93, 0xC5, 0xFD), bold=True)
    d.text(s, 64, 200, 1100, 160, ["Touchless Presentation Control via", "Real-Time Hand Gesture Recognition"], 46, LIGHT)
    d.text(s, 64, 395, 1100, 40, f"From concept to a tested app: {len(lm) + len(img)} models compared on "
           f"{S['hands_with_landmarks'] / 1e6:.1f} M annotated hands", 18, RGBColor(0x94, 0xA3, 0xB8))
    ln = s.shapes.add_connector(1, px(64), px(600), px(1216), px(600)); ln.line.color.rgb = RGBColor(0x33, 0x41, 0x55)
    d.text(s, 64, 626, 300, 16, "PRESENTER", 9, RGBColor(0x94, 0xA3, 0xB8), bold=True)
    d.text(s, 64, 644, 400, 24, "Dias Sagatov", 15, WHITE, bold=True)
    d.notes(s, "Concept -> research -> working app. Everything shown is reproducible with run.bat research.")

    # 2 - problem & questions
    s = d.slide()
    d.title(s, "Problem & Research Questions", "Section 1")
    d.card(s, 64, 150, 560, 250, "THE CORE PROBLEM", "Presenters are tethered to the laptop",
           ["Keyboards and clickers restrict movement and natural delivery.",
            "Goal: webcam-only control with four gestures, no extra hardware."])
    d.card(s, 656, 150, 560, 250, "HARDEST PART", "Never fire by accident",
           ["Speakers move their hands constantly while talking.",
            "A wrong slide change is the error the audience notices, so the false-trigger rate is our key metric."],
           (AMBER_BG, AMBER_TX))
    qs = ["How much does learning improve over rules and a colour-based baseline?",
          "Do image CNNs beat lightweight models on hand landmarks, and at what CPU cost?",
          "Which preprocessing steps matter, and how much data is needed?",
          "Does the full system reach the concept target of > 90% correct triggers live?"]
    for i, q in enumerate(qs):
        x = 64 + i * 292
        d.rect(s, x, 425, 276, 200)
        d.circle(s, x + 22, 445, 40, f"Q{i + 1}", BLUE if i < 3 else GREEN)
        d.text(s, x + 22, 500, 236, 120, q, 13, TEXT)

    # 3 - architecture
    s = d.slide()
    d.title(s, "Final Architecture", "Section 2")
    d.rect(s, 64, 146, 1152, 146)
    steps = [("Webcam", "720p, ~20-30 FPS"), ("MediaPipe Hands", "21 landmarks"), ("Normalisation", "wrist, palm scale, chirality"),
             ("LightGBM", "82 features, 1 ms"), ("FSM Trigger", "hold, cooldown, release")]
    for i, (a, b) in enumerate(steps):
        cx = 64 + 115 + i * 230
        d.circle(s, cx - 24, 170, 48, str(i + 1), GREEN if i == 4 else BLUE)
        d.text(s, cx - 110, 228, 220, 22, a, 14, NAVY, bold=True, align=PP_ALIGN.CENTER)
        d.text(s, cx - 110, 250, 220, 20, b, 10.5, MUTED, align=PP_ALIGN.CENTER)
        if i < 4:
            d.text(s, cx + 95, 182, 40, 30, "\u2192", 20, RGBColor(0x94, 0xA3, 0xB8), align=PP_ALIGN.CENTER)
    cmds = CFG.commands
    d.rect(s, 64, 312, 560, 330)
    d.pill(s, 92, 336, "GESTURE MAP")
    rows = [("\u261D  one", cmds["one"]["name"], "\u2192"), ("\u270C  peace", cmds["peace"]["name"], "\u2190"),
            ("\U0001F44C  ok", cmds["ok"]["name"], "F5"), ("\U0001F918  rock", cmds["rock"]["name"], "Esc")]
    for i, (g, n, k) in enumerate(rows):
        y = 386 + i * 58
        d.text(s, 92, y, 170, 30, g, 17, NAVY, bold=True, font="Segoe UI Emoji")
        d.text(s, 270, y + 2, 230, 30, n, 15, TEXT)
        d.rect(s, 520, y - 2, 74, 34, fill=WHITE, radius=0.2)
        d.text(s, 520, y + 4, 74, 26, k, 13, NAVY, bold=True, align=PP_ALIGN.CENTER)
    d.card(s, 656, 312, 560, 330, "WHAT CHANGED SINCE THE CONCEPT", "Geometry rules \u2192 learned classifier",
           [f"Rules mis-fire on {rules.ftr * 100:.0f}% of non-command poses; LightGBM on {br.ftr * 100:.1f}% ({ratio:.0f}x fewer).",
            "Everything else of the concept stayed: MediaPipe on CPU, wrist-origin normalisation, FSM with 0.8 s hold for Start/End."],
           (GREEN_BG, GREEN_TX))

    # 4 - data
    s = d.slide()
    d.title(s, "Data: HaGRIDv2, 1.3 M Annotated Hands", "Section 3")
    d.stat(s, 64, 150, 270, f"{S['hands_with_landmarks'] / 1e6:.2f} M", "hands with MediaPipe landmarks")
    d.stat(s, 352, 150, 270, f"{S['users']:,}", "different people")
    d.stat(s, 64, 286, 270, f"{S['hagrid_gestures']}", "HaGRID gesture classes \u2192 4 commands + other")
    d.stat(s, 352, 286, 270, f"{S['sampled_hands']:,}", "hands sampled (balanced, CPU-friendly)", GREEN)
    d.card(s, 64, 424, 558, 220, "RIGOUR", "Evaluation on unseen people",
           [f"Subject-disjoint splits verified: train/test share {S['user_overlap']['train&test']} of {S['users']:,} users.",
            "'other' = all 30 non-command classes incl. look-alikes (two_up, peace_inverted, three, point).",
            "Image sizes read from JPEG headers via HTTP range requests to undo MediaPipe's aspect distortion."], body_size=12)
    d.image(s, FIGURES / "dataset.png", 650, 150, w=566)
    d.image(s, FIGURES / "mean_poses.png", 650, 450, w=566)

    # 5 - methods
    s = d.slide()
    d.title(s, "Five Families of Models, One Protocol", "Section 4")
    fams = [("NO AI", "Skin colour + contours", "Concept's industrial baseline: YCrCb mask, convexity defects, finger count.", RED_BG, RED_TX),
            ("RULES", "Finger geometry", "Joint angles \u2192 finger states \u2192 decision table. Thresholds grid-searched.", AMBER_BG, AMBER_TX),
            ("CLASSICAL ML", "k-NN, LogReg, SVM, RF, LightGBM", "Raw 42 coords vs 82 engineered features. Tuned on val.", INDIGO_BG, INDIGO_TX),
            ("NEURAL", "MLPs on landmarks", "PyTorch, augmentation, early stopping; exported to NumPy.", INDIGO_BG, INDIGO_TX),
            ("IMAGE CNN", "MobileNetV3, ResNet-18, EffNet-B0", "ImageNet transfer, fine-tuned on hand crops on CPU.", GREEN_BG, GREEN_TX)]
    for i, (tag, head, body, bg, fg) in enumerate(fams):
        x = 64 + i * 233
        d.rect(s, x, 150, 218, 300)
        d.pill(s, x + 18, 172, tag, bg, fg)
        d.text(s, x + 18, 220, 185, 60, head, 15, NAVY, bold=True)
        d.text(s, x + 18, 290, 185, 150, body, 12, TEXT)
    d.card(s, 64, 474, 1152, 170, "SAME METRICS FOR EVERY MODEL", "Accuracy is not enough for a remote control",
           ["macro-F1  \u2022  false-trigger rate (other \u2192 any command)  \u2022  recall at the app's 0.8 confidence  \u2022  "
            "CPU latency for ONE hand (batch = 1, p95)  \u2022  model size.   Test split used once per final model."])

    # 6 - main results
    s = d.slide()
    d.title(s, "Results: Learned Models vs Rules", "Section 5")
    d.image(s, FIGURES / "models_f1_ftr.png", 64, 140, w=800)
    d.stat(s, 890, 150, 326, f"{br.macro_f1 * 100:.2f}%", f"macro-F1, {best['model']} ({int(br.n):,} unseen hands)", GREEN)
    d.stat(s, 890, 284, 326, f"{br.ftr * 100:.2f}%", f"false-trigger rate (rules: {rules.ftr * 100:.1f}%)", GREEN)
    d.stat(s, 890, 418, 326, f"{ratio:.0f}x", "fewer accidental commands than geometry rules", BLUE)
    d.text(s, 890, 556, 326, 90, "Every learned model beats the rules; engineered features help weak models (k-NN, LogReg) most.", 12, MUTED)

    # 7 - confusion
    s = d.slide()
    d.title(s, "Where the Rules Fail", "Section 5")
    d.image(s, FIGURES / "confusion.png", 64, 140, w=820)
    d.card(s, 910, 140, 306, 500, "ERROR ANALYSIS", "Look-alikes break rules",
           ["Rules label many 'other' poses as commands: two fingers together, three fingers and pointing satisfy the finger table.",
            "The learned model separates them from subtle geometry: finger spread, joint angles and orientation.",
            "Remaining errors are mostly 'command \u2192 other', which delays a slide rather than changing it wrongly."],
           (RED_BG, RED_TX), body_size=12)

    # 8 - pixels vs landmarks
    if not img.empty:
        s = d.slide()
        d.title(s, "Pixels vs Landmarks on the Same Images", "Section 5")
        d.image(s, FIGURES / "image_benchmark.png", 64, 140, h=500)
        skin = img[img.family == "baseline-image"]
        cnn = img[img.family == "cnn-image"].sort_values("macro_f1")
        eq = img[img.model.str.contains("equal data")].sort_values("macro_f1")
        bullets = []
        if len(skin):
            bullets.append(f"Colour baseline: {skin.iloc[0].macro_f1 * 100:.0f}% F1 (concept expected 65-70%).")
        if len(cnn):
            bullets.append(f"Best CNN: {cnn.iloc[-1].macro_f1 * 100:.1f}% F1, {cnn.iloc[-1].latency_ms_median:.0f} ms, "
                           f"{cnn.iloc[-1].size_kb / 1024:.0f} MB.")
        if len(eq):
            bullets.append(f"Landmarks with the same 2 000 images: {eq.iloc[-1].macro_f1 * 100:.1f}% F1. MediaPipe removes background and light.")
        d.card(s, 900, 140, 316, 500, "FINDING", "Landmarks win", bullets, (GREEN_BG, GREEN_TX), body_size=12)

    # 9 - speed
    s = d.slide()
    d.title(s, "Accuracy vs Speed on a Laptop CPU", "Section 5")
    d.image(s, FIGURES / "speed_accuracy.png", 64, 140, h=500)
    d.card(s, 900, 140, 316, 500, "MODEL SELECTION", best["model"],
           ["Rule fixed in advance: p95 \u2264 5 ms, size \u2264 10 MB, then max(F1 \u2212 FTR).",
            f"MediaPipe already needs ~{mp_ms:.0f} ms per frame; the classifier adds {br.latency_ms_median:.1f} ms.",
            f"Random Forest and k-NN are accurate but too slow; CNNs are {cnn_x[0]:.0f}-{cnn_x[1]:.0f}x slower per hand."],
           (GREEN_BG, GREEN_TX), body_size=12)

    # 10 - ablation + learning curve
    s = d.slide()
    d.title(s, "Ablations & How Much Data Is Needed", "Section 5")
    d.image(s, FIGURES / "ablation.png", 64, 140, h=245)
    d.image(s, FIGURES / "learning_curve.png", 64, 400, h=245)
    lcb = D["lc"][D["lc"].base == best["model"]].sort_values("train_size")
    if len(lcb) >= 2:
        d.card(s, 780, 400, 436, 246, "TAKEAWAY", "Big public data pays off",
               [f"{int(lcb.iloc[0].train_size)} hands: FTR {lcb.iloc[0].ftr * 100:.1f}%  \u2192  "
                f"{int(lcb.iloc[-1].train_size):,} hands: FTR {lcb.iloc[-1].ftr * 100:.2f}%.",
                "Ablation: removing both aspect fix and chirality canon raises FTR for both models; "
                "single removals are within noise."], body_size=12)

    # 11 - FSM
    s = d.slide()
    d.title(s, "Accidental Trigger Filter (FSM)", "Section 6")
    states = [("IDLE", "no confident command", MUTED), ("ARMING", "same gesture held,\nprogress bar", BLUE),
              ("FIRE", "key sent once", GREEN), ("COOLDOWN", f"{CFG.trigger['cooldown_seconds']} s nothing fires", BLUE),
              ("LOCKED", "lower the hand\nto re-arm", BLUE)]
    d.rect(s, 64, 146, 1152, 150)
    for i, (a, b, c) in enumerate(states):
        x = 64 + 40 + i * 225
        d.rect(s, x, 170, 180, 100, fill=WHITE, line=c, radius=0.15)
        d.text(s, x, 185, 180, 26, a, 15, c, bold=True, align=PP_ALIGN.CENTER)
        d.text(s, x + 10, 215, 160, 50, b, 10.5, MUTED, align=PP_ALIGN.CENTER)
        if i < 4:
            d.text(s, x + 182, 200, 40, 30, "\u2192", 20, RGBColor(0x94, 0xA3, 0xB8), align=PP_ALIGN.CENTER)
    t = CFG.trigger
    d.card(s, 64, 316, 560, 326, "RULES", "Designed for presenters",
           [f"Frame counts only if confidence \u2265 {t['min_confidence']}.",
            f"Hold {t['hold_seconds']} s for Next/Previous, {t['hold_seconds_long']} s for Start/End.",
            f"\u2265 {int(t['hold_ratio'] * 100)}% agreeing frames; glitches < 0.2 s bridged.",
            "Holding a finger up never skips several slides."], body_size=12)
    d.card(s, 656, 316, 560, 326, "BUG FOUND IN LIVE TESTING", "V sign needed 2-3 s to fire",
           ["Per-frame webcam logs: confidence 1.00 on every frame, so the model was fine.",
            "Cause: hold time measured only inside the sliding window, it could not reach 0.5 s at ~19 FPS.",
            "Fix + regression test at random 15-25 FPS. Replay of the same recording: fires after 0.50-0.57 s."],
           (AMBER_BG, AMBER_TX), body_size=12)

    # 12 - live test
    s = d.slide()
    d.title(s, "Live Evaluation with a Webcam", "Section 7")
    if L:
        d.image(s, FIGURES / "live_test.png", 64, 140, h=380)
        d.stat(s, 820, 150, 396, f"{L['overall_accuracy'] * 100:.1f}%", f"correct commands ({len(L['trials'])} prompts, target > 90%)",
               GREEN if L["overall_accuracy"] > 0.9 else AMBER_TX)
        d.stat(s, 820, 286, 396, f"{L['false_triggers']}", f"false triggers in {L['talk_seconds'] / 60:.1f} min of natural talking",
               GREEN if L["false_triggers"] <= 1 else AMBER_TX)
        lat = [p["mean_latency_s"] for p in L["per_gesture"].values() if p["mean_latency_s"]]
        if lat:
            d.stat(s, 820, 422, 396, f"{sum(lat) / len(lat):.1f} s", "prompt \u2192 command, incl. reading & raising the hand", BLUE)
        d.text(s, 64, 540, 740, 100, "Protocol: random command prompts, correct = requested command fires within 4 s; then free talk "
               "with gestures and no commands. Laptop webcam, indoor light, one presenter.", 12, MUTED)
    else:
        d.card(s, 64, 150, 1152, 300, "PENDING", "Run the live test", ["run.bat livetest, then run.bat report"], (AMBER_BG, AMBER_TX))

    # 13 - app
    s = d.slide()
    d.title(s, "The Application", "Section 8")
    steps = [("Double-click run.bat", "first start installs everything into a local venv"),
             ("Click into PowerPoint", "or Google Slides / any PDF viewer"),
             ("Present with gestures", "preview window shows skeleton, state, progress"),
             ("Pause any time", "Ctrl+Alt+P global hotkey, Q to quit")]
    for i, (a, b) in enumerate(steps):
        y = 150 + i * 92
        d.circle(s, 64, y + 8, 48, str(i + 1), GREEN if i == 2 else BLUE)
        d.text(s, 130, y + 6, 450, 26, a, 16, NAVY, bold=True)
        d.text(s, 130, y + 34, 450, 40, b, 12, MUTED)
    d.card(s, 656, 150, 560, 230, "ENGINEERING", "Built to be used, not just demoed",
           ["config.yaml: gesture \u2192 key mapping and FSM thresholds.",
            "run.bat dry rehearsal mode, run.bat collect for own samples, run.bat livetest.",
            "Every fired command is logged with time and confidence."], body_size=12)
    d.card(s, 656, 400, 560, 242, "QUALITY", "Automated tests",
           ["Normalisation invariances, rules, FSM timing & debouncing, key sending.",
            "End-to-end scripted presentation through the full pipeline.",
            "Model save/load and NumPy-vs-PyTorch equivalence."], (GREEN_BG, GREEN_TX), body_size=12)

    # 14 - concept targets vs achieved
    s = d.slide()
    d.title(s, "Concept Targets vs Achieved", "Section 9")
    skin = img[img.family == "baseline-image"] if not img.empty else pd.DataFrame()
    rows = [("Accuracy", "> 90% (30 triggers / gesture, live)",
             (f"{L['overall_accuracy'] * 100:.1f}% live ({len(L['trials'])} prompts); lowest: "
              + "{} {:.1f}%".format(*min(((g, p['accuracy'] * 100) for g, p in L['per_gesture'].items()), key=lambda t: t[1])))
             if L else "pending live test",
             (("partly" if min(p["accuracy"] for p in L["per_gesture"].values()) < 0.9 else True)
              if L["overall_accuracy"] > 0.9 else False) if L else None),
            ("Offline accuracy", "-", f"{br.accuracy * 100:.2f}% on {int(br.n):,} unseen hands", True),
            ("Colour baseline", "~65-70%", f"{skin.iloc[0].accuracy * 100:.0f}% on varied photos" if len(skin) else "-", None),
            ("Hold before firing", "0.8 s", f"{t['hold_seconds_long']} s Start/End, {t['hold_seconds']} s Next/Prev", True),
            ("Hardware", "CPU only", f"CPU only, ~{mp_ms + br.latency_ms_median:.0f} ms per frame", True),
            ("Stack", "Python, OpenCV, MediaPipe, pynput", "+ LightGBM, scikit-learn, PyTorch (research)", True)]
    d.rect(s, 64, 146, 1152, 56, fill=NAVY, line=None, radius=0.1)
    for x, h_ in ((90, "Item"), (330, "Concept"), (690, "Achieved")):
        d.text(s, x, 162, 330, 26, h_, 14, WHITE, bold=True)
    for i, (a, b, c, ok) in enumerate(rows):
        y = 214 + i * 70
        d.rect(s, 64, y, 1152, 60, fill=CARD if i % 2 == 0 else WHITE)
        d.text(s, 90, y + 18, 230, 26, a, 14, NAVY, bold=True)
        d.text(s, 330, y + 18, 350, 26, b, 13, TEXT)
        d.text(s, 690, y + 18, 440, 26, c, 13, TEXT, bold=True)
        if ok == "partly":
            d.pill(s, 1100, y + 16, "OVERALL MET", AMBER_BG, AMBER_TX)
        elif ok is not None:
            d.pill(s, 1120, y + 16, "MET" if ok else "NOT MET", GREEN_BG if ok else RED_BG, GREEN_TX if ok else RED_TX)

    # 15 - conclusion
    s = d.slide()
    d.title(s, "Conclusion & Next Steps", "Section 10")
    d.card(s, 64, 150, 560, 490, "ANSWERS", "What the research showed",
           [f"Q1: learning cuts accidental commands {ratio:.0f}x vs rules; colour thresholds are unusable on real scenes.",
            f"Q2: landmark models beat CNNs, even with the same 2 000 images, at {cnn_x[0]:.0f}-{cnn_x[1]:.0f}x less compute.",
            "Q3: data volume matters most; aspect + chirality normalisation help together, single steps are within noise.",
            f"Q4: live test {L['overall_accuracy'] * 100:.1f}% correct commands." if L else "Q4: live test pending."],
           (GREEN_BG, GREEN_TX), body_size=13)
    d.card(s, 656, 150, 560, 490, "NEXT STEPS", "Where to go from here",
           ["Live study with more presenters, rooms and distances.",
            "Dynamic gestures (swipes) with a sequence model on landmark windows.",
            "Region-of-interest crop to keep small, distant hands detectable.",
            "Personal fine-tuning from a 2-minute recording in the app."], body_size=13)

    # 16 - add-on: open-palm swipes
    from gestureflow.swipe import SwipeConfig
    sc = SwipeConfig.from_dict(CFG.swipe)
    s = d.slide()
    d.title(s, "Add-on: Open-Palm Swipes", "Extra feature")
    d.rect(s, 64, 146, 1152, 112)
    flow = [("MediaPipe", "same 21 landmarks"), ("Open palm?", "4 fingers straight"),
            ("Track palm centre", f"last {sc.max_duration:g} s"), ("Swipe?", f"\u2265 {sc.min_distance * 100:.0f}% of width, horizontal"),
            ("Next / Previous", "\u2190 / \u2192 key")]
    for i, (a, b) in enumerate(flow):
        cx = 64 + 115 + i * 230
        d.circle(s, cx - 18, 160, 36, str(i + 1), GREEN if i == 4 else BLUE)
        d.text(s, cx - 110, 204, 220, 22, a, 13, NAVY, bold=True, align=PP_ALIGN.CENTER)
        d.text(s, cx - 110, 226, 220, 20, b, 10, MUTED, align=PP_ALIGN.CENTER)
        if i < 4:
            d.text(s, cx + 95, 166, 40, 30, "\u2192", 18, RGBColor(0x94, 0xA3, 0xB8), align=PP_ALIGN.CENTER)
    d.card(s, 64, 276, 520, 370, "RULES", "\u270B to the left = Next, to the right = Previous",
           [f"Open palm: index, middle, ring, little finger straight (> {sc.palm_straight_deg:g}\u00b0); thumb ignored. "
            "No new model: reuses the finger geometry of the rule baseline.",
            f"Fires when the palm centre moves \u2265 {sc.min_distance * 100:.0f}% of the frame width within {sc.max_duration:g} s, "
            f"with vertical move \u2264 {sc.max_vertical_ratio:g} \u00d7 horizontal.",
            f"Palm lost > {sc.max_gap:g} s \u2192 track restarts. After a swipe: {sc.cooldown_seconds:g} s cooldown (ignores the hand moving back).",
            "Swipes and static gestures block each other for 1 s: one movement never changes two slides.",
            "Check on HaGRID test: palm / stop / four = 100% open palm; one / peace / rock = 0%, ok = 1%. 22 automated tests."],
           (GREEN_BG, GREEN_TX), body_size=12)
    d.rect(s, 604, 276, 612, 370, fill=NAVY, line=None, radius=0.04)
    d.text(s, 628, 292, 560, 20, "pipeline.py \u2014 GesturePipeline.process()  (simplified)", 10, RGBColor(0x93, 0xC5, 0xFD), bold=True)
    code = [
        ("status = self.trigger.update(label, conf, t)", "# FSM"),
        ("", ""),
        ("if self.swipe is not None:", "# add-on (config)"),
        ("    if status.fired:", ""),
        ("        self.swipe.block(t)", "# no swipe after cmd"),
        ("    center = None", ""),
        ("    if hand and is_open_palm(hand.pixels):", ""),
        ("        center = palm_center(hand.pixels, width)", ""),
        ("    swipe = self.swipe.update(center, t)", ""),
        ("    if swipe.fired:", "# 'left' / 'right'"),
        ("        self.trigger.block(t)", "# no gesture after swipe"),
        ("", ""),
        ("return FrameResult(..., status, ..., swipe)", ""),
    ]
    for i, (line, comment) in enumerate(code):
        y = 324 + i * 22
        d.text(s, 628, y, 560, 20, line or " ", 10.5, RGBColor(0xE2, 0xE8, 0xF0), font="Consolas")
        if comment:
            d.text(s, 1010, y, 200, 20, comment, 10.5, RGBColor(0x6E, 0xE7, 0xB7), font="Consolas")
    d.text(s, 628, 614, 560, 20, "app.py sends the key of commands[swipe.command] and logs it as swipe_left / swipe_right",
           9.5, RGBColor(0x94, 0xA3, 0xB8))

    # 17 - thanks
    s = d.slide(dark=True)
    d.text(s, 64, 260, 1100, 80, "Thank you!", 54, LIGHT)
    d.text(s, 64, 350, 1100, 40, "Live demo: run.bat", 20, RGBColor(0x94, 0xA3, 0xB8))
    apply_speaker_notes(d.prs, REPORTS / "speaker_script.md")
    d.save(REPORTS / "GestureFlow_final.pptx")


def apply_speaker_notes(prs, script_path):
    """Put the 'Say:' text of each '## Slide N' section of the speaker script into the slide notes."""
    import re

    if not script_path.exists():
        return
    notes, cur, in_say = {}, None, False
    for line in script_path.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^## Slide (\d+)", line)
        if m:
            cur, in_say = int(m.group(1)), False
            notes[cur] = []
            continue
        if line.startswith("# "):
            cur = None
        if cur is None:
            continue
        if line.startswith("**Say:**"):
            in_say = True
        elif line.startswith("**"):
            in_say = False
        elif in_say and line.startswith("> "):
            notes[cur].append(line[2:])
    for i, slide in enumerate(prs.slides, start=1):
        if notes.get(i):
            slide.notes_slide.notes_text_frame.text = "\n\n".join(notes[i])
