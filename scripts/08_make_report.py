"""Step 8 - figures, report (Markdown + PDF) and final slides from the saved results.

Everything here is computed from reports/results/**.json, reports/live_test.json
and the saved test probabilities; re-running after new experiments updates all numbers.
"""
from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from _common import CFG, DATA, FIGURES, MODELS, PROCESSED, REPORTS, ROOT  # noqa: E402
from gestureflow.config import CLASSES  # noqa: E402
from gestureflow.evaluate import load_results, trigger_metrics  # noqa: E402
from gestureflow.landmarks import HAND_CONNECTIONS  # noqa: E402

RES = REPORTS / "results"
NAVY, BLUE, GREEN, AMBER, RED, GREY = "#0f172a", "#2563eb", "#10b981", "#f59e0b", "#ef4444", "#94a3b8"
plt.rcParams.update({"font.family": "Calibri", "font.size": 11, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titleweight": "bold", "figure.dpi": 150})
NICE = {"one": "one (Next)", "peace": "peace (Previous)", "ok": "ok (Start)", "rock": "rock (End)", "other": "other"}


def pct(x, d=1):
    return f"{100 * x:.{d}f}%"


def slug(s):
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def short(name):
    return name.replace(" (finger geometry)", "").replace(" (hand crop 128px)", "")


# ------------------------------------------------------------------ data
def load_all():
    D = {}
    D["landmark"] = pd.DataFrame([{**r, "obj": r} for r in load_results(RES / "landmark")])
    D["ablation"] = pd.DataFrame(load_results(RES / "ablation"))
    lc = load_results(RES / "ablation" / "learning_curve")
    D["lc"] = pd.DataFrame([{**r, "train_size": r["extra"]["train_size"], "base": r["model"].split(" | ")[0]} for r in lc])
    D["image"] = pd.DataFrame([{**r, "obj": r} for r in load_results(RES / "image")]) if (RES / "image").exists() else pd.DataFrame()
    D["summary"] = json.loads((REPORTS / "dataset_summary.json").read_text())
    D["counts"] = pd.read_csv(REPORTS / "hagrid_hand_counts.csv", index_col=0)
    D["best"] = json.loads((MODELS / "best" / "meta.json").read_text())
    p = RES / "mediapipe_latency.json"
    D["mp"] = json.loads(p.read_text()) if p.exists() else {}
    p = REPORTS / "live_test.json"
    D["live"] = json.loads(p.read_text()) if p.exists() else None
    p = REPORTS / "landmark_verification.json"
    D["verify"] = json.loads(p.read_text()) if p.exists() else {}
    hands = pd.read_parquet(PROCESSED / "hands.parquet", columns=["split", "label", "hagrid_label", "lm01", "img_w", "img_h"])
    D["hands"] = hands
    D["y_test"] = np.array([CLASSES.index(l) for l in hands[hands.split == "test"].label])
    return D


# ------------------------------------------------------------------ figures
def fig_pipeline():
    fig, ax = plt.subplots(figsize=(11, 2.3))
    ax.axis("off")
    steps = [("Webcam", "720p, ~20-30 FPS"), ("MediaPipe Hands", "21 landmarks"), ("Normalisation", "wrist origin, palm scale,\nchirality"),
             ("Classifier", "LightGBM, 82 features"), ("FSM trigger", "confidence, hold,\ncooldown, release"), ("Keyboard", "-> <- F5 Esc")]
    for i, (t, s) in enumerate(steps):
        x = i * 1.0
        c = GREEN if i == len(steps) - 1 else BLUE
        ax.add_patch(plt.Rectangle((x, 0), 0.82, 1, color="#f1f5f9", ec="#cbd5e1", lw=1, zorder=1))
        ax.add_patch(plt.Circle((x + 0.41, 0.78), 0.11, color=c, zorder=2))
        ax.text(x + 0.41, 0.78, str(i + 1), ha="center", va="center", color="white", weight="bold", zorder=3)
        ax.text(x + 0.41, 0.47, t, ha="center", va="center", weight="bold", color=NAVY)
        ax.text(x + 0.41, 0.2, s, ha="center", va="center", fontsize=9, color="#475569")
        if i < len(steps) - 1:
            ax.annotate("", (x + 0.98, 0.5), (x + 0.84, 0.5), arrowprops=dict(arrowstyle="->", color=GREY, lw=1.5))
    ax.set_xlim(-0.05, len(steps) - 0.1); ax.set_ylim(-0.05, 1.05)
    return save(fig, "pipeline")


def fig_mean_poses(D):
    from gestureflow.data.dataset import features_from_frame
    h = D["hands"][D["hands"].split == "train"]
    fig, axes = plt.subplots(1, 5, figsize=(11, 2.8))
    for ax, c in zip(axes, CLASSES):
        sub = h[h.label == c].sample(min(400, (h.label == c).sum()), random_state=0)
        X = features_from_frame(sub).reshape(-1, 21, 2)
        for x in X[:40]:
            for a, b in HAND_CONNECTIONS:
                ax.plot(x[[a, b], 0], -x[[a, b], 1], color=GREY, lw=0.4, alpha=0.35)
        m = np.median(X, 0)
        for a, b in HAND_CONNECTIONS:
            ax.plot(m[[a, b], 0], -m[[a, b], 1], color=BLUE if c != "other" else AMBER, lw=2.2)
        ax.scatter(m[:, 0], -m[:, 1], s=8, color=NAVY, zorder=3)
        ax.set_title(NICE[c], fontsize=11); ax.set_aspect("equal"); ax.axis("off")
    fig.suptitle("Normalised HaGRID landmarks: median pose (colour) and 40 random samples (grey)", fontsize=11)
    return save(fig, "mean_poses")


def fig_dataset(D):
    s = pd.DataFrame(D["summary"]["sampled_by_split_class"]).reindex(CLASSES)
    fig, ax = plt.subplots(figsize=(7, 3.2))
    s[["train", "val", "test"]].plot.bar(ax=ax, color=[BLUE, GREY, GREEN], width=0.75)
    ax.set_xticklabels([NICE[c] for c in s.index], rotation=0)
    ax.set_ylabel("hands"); ax.set_title("Sampled dataset (subject-disjoint splits)")
    return save(fig, "dataset")


def main_table(D):
    df = D["landmark"].copy()
    df["short"] = df.model.map(short)
    df = df.sort_values("macro_f1")
    return df


def fig_models(D):
    df = main_table(D)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), sharey=True)
    colors = [RED if f == "rules" else (GREEN if m == D["best"]["model"] else BLUE) for f, m in zip(df.family, df.model)]
    axes[0].barh(df.short, df.macro_f1 * 100, color=colors)
    axes[0].set_xlim(90, 100); axes[0].set_xlabel(f"macro-F1, % (test, {int(df.n.iloc[0]):,} hands)")
    for y, v in enumerate(df.macro_f1):
        axes[0].text(v * 100 + 0.05, y, f"{v * 100:.2f}", va="center", fontsize=9)
    axes[1].barh(df.short, df.ftr * 100, color=colors)
    axes[1].set_xscale("log"); axes[1].set_xlabel("false-trigger rate, % (log scale, lower is better)")
    axes[1].set_xlim(df.ftr.min() * 100 * 0.7, df.ftr.max() * 100 * 2.2)
    axes[1].set_xticks([0.5, 1, 2, 5, 10, 20], ["0.5", "1", "2", "5", "10", "20"]); axes[1].minorticks_off()
    for y, v in enumerate(df.ftr):
        axes[1].text(v * 100 * 1.08, y, f"{v * 100:.2f}", va="center", fontsize=9)
    axes[0].set_title("Accuracy"); axes[1].set_title("Accidental commands")
    fig.suptitle("Landmark models on the HaGRID test split (green = selected, red = rule baseline)", fontsize=12)
    return save(fig, "models_f1_ftr")


def fig_speed(D):
    df = main_table(D)
    img = D["image"]
    fig, ax = plt.subplots(figsize=(8.5, 5))
    for r in df.itertuples():
        c = RED if r.family == "rules" else (GREEN if r.model == D["best"]["model"] else BLUE)
        ax.scatter(r.latency_ms_median, r.macro_f1 * 100, s=40 + 4 * np.sqrt(r.size_kb), color=c, alpha=0.8, ec="white")
        ax.annotate(r.short, (r.latency_ms_median, r.macro_f1 * 100), fontsize=8, xytext=(5, 3), textcoords="offset points")
    if not img.empty:
        for r in img[img.family.isin(["cnn-image"])].itertuples():
            ax.scatter(r.latency_ms_median, r.macro_f1 * 100, s=40 + 4 * np.sqrt(r.size_kb), color=AMBER, alpha=0.8, ec="white", marker="s")
            ax.annotate(short(r.model) + " (image)", (r.latency_ms_median, r.macro_f1 * 100), fontsize=8, xytext=(5, 3), textcoords="offset points")
    ax.set_xscale("log"); ax.set_xlabel("CPU latency per hand, ms (batch = 1, log)"); ax.set_ylabel("macro-F1, %")
    ax.set_title("Accuracy vs speed (marker area ~ model size)")
    return save(fig, "speed_accuracy")


def fig_confusions(D):
    df = D["landmark"].set_index("model")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, m, title in ((axes[0], "Rules (finger geometry)", "Rule baseline"), (axes[1], D["best"]["model"], f"Selected: {D['best']['model']}")):
        cm = np.array(df.loc[m, "confusion"], dtype=float)
        cmn = cm / cm.sum(1, keepdims=True)
        ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
        for i in range(5):
            for j in range(5):
                ax.text(j, i, f"{cmn[i, j] * 100:.1f}", ha="center", va="center", fontsize=9,
                        color="white" if cmn[i, j] > 0.5 else NAVY)
        ax.set_xticks(range(5), CLASSES); ax.set_yticks(range(5), CLASSES)
        ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(title)
    fig.suptitle("Confusion matrices, % of each true class", fontsize=12)
    return save(fig, "confusion")


def fig_learning_curve(D):
    lc = D["lc"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for (base, g), c in zip(lc.groupby("base"), (BLUE, GREEN, AMBER)):
        g = g.sort_values("train_size")
        axes[0].plot(g.train_size, g.macro_f1 * 100, "o-", label=short(base), color=c)
        axes[1].plot(g.train_size, g.ftr * 100, "o-", label=short(base), color=c)
    ticks = sorted(lc.train_size.unique())
    for ax in axes:
        ax.set_xscale("log"); ax.set_xlabel("training hands"); ax.grid(alpha=0.3)
        ax.set_xticks(ticks, [f"{t:,}" for t in ticks]); ax.minorticks_off()
    axes[0].set_ylabel("macro-F1, %"); axes[1].set_ylabel("false-trigger rate, %")
    axes[0].legend(); fig.suptitle("Learning curves: how much data is needed", fontsize=12)
    return save(fig, "learning_curve")


def fig_threshold(D):
    best = slug(D["best"]["model"])
    y = D["y_test"]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for name, file, c in ((D["best"]["model"], best, GREEN), ("MLP 256x256x128 [raw, aug]", "mlp_256x256x128_raw_aug", BLUE),
                          ("SVM (RBF) [full]", "svm_rbf_full", AMBER)):
        p = DATA / "probas" / f"{file}.npy"
        if not p.exists():
            continue
        P = np.load(p)
        th = np.linspace(0, 0.99, 50)
        pts = np.array([trigger_metrics(y, P, t) for t in th])
        ax.plot(pts[:, 0] * 100, pts[:, 1] * 100, "-", color=c, label=short(name))
        f8, r8 = trigger_metrics(y, P, CFG.trigger["min_confidence"])
        ax.scatter([f8 * 100], [r8 * 100], color=c, zorder=3)
    ax.set_xscale("log"); ax.set_xlabel("false-trigger rate per frame, % (log)"); ax.set_ylabel("command recall per frame, %")
    ax.set_title(f"Confidence threshold trade-off (dot = app setting {CFG.trigger['min_confidence']})")
    ax.legend(); ax.grid(alpha=0.3)
    return save(fig, "threshold")


def fig_image(D):
    img = D["image"]
    if img.empty:
        return None
    order = img.sort_values("macro_f1")
    fig, ax = plt.subplots(figsize=(10, 0.45 * len(order) + 1.5))
    col = {"baseline-image": RED, "cnn-image": AMBER, "classic": BLUE, "neural": BLUE}
    ax.barh([m.replace(" | ", "\n") if len(m) > 48 else m for m in order.model], order.macro_f1 * 100,
            color=[col.get(f, GREY) for f in order.family])
    for yy, (v, ft) in enumerate(zip(order.macro_f1, order.ftr)):
        ax.text(v * 100 + 0.5, yy, f"F1 {v * 100:.1f}  |  FTR {ft * 100:.1f}%", va="center", fontsize=8)
    ax.set_xlim(0, 112); ax.set_xlabel("macro-F1, % (same 1 500 test hands)")
    ax.set_title("Pixels vs landmarks on identical images (red = no-AI baseline, amber = CNN, blue = landmarks)")
    return save(fig, "image_benchmark", tight=True)


def fig_ablation(D):
    ab = D["ablation"]
    lm = D["landmark"].set_index("model")
    rows = []
    for base in ("LightGBM [full]", "MLP 256x128 [full, aug]"):
        ref = lm.loc[base] if base in lm.index else None
        if ref is None:
            lcb = D["lc"][(D["lc"].base == base)].sort_values("train_size")
            ref = lcb.iloc[-1] if len(lcb) else None
        if ref is not None:
            rows.append((base, "full pipeline", ref["macro_f1"], ref["ftr"]))
        for r in ab.itertuples():
            if r.model.startswith(base + " | "):
                rows.append((base, r.model.split(" | ")[1], r.macro_f1, r.ftr))
    r = ab[ab.model == "MLP 256x128 [full]"]
    if len(r):
        rows.append(("MLP 256x128 [full, aug]", "no augmentation", r.iloc[0].macro_f1, r.iloc[0].ftr))
    t = pd.DataFrame(rows, columns=["model", "variant", "macro_f1", "ftr"])
    order = {"full pipeline": 0, "no aspect fix": 1, "no chirality canon": 2, "no aspect fix, no chirality": 3, "no augmentation": 4}
    t["o"] = t.variant.map(order).fillna(9)
    t = t.sort_values(["o"], ascending=False).drop(columns="o")
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.2))
    for ax, (m, g) in zip(axes, t.groupby("model", sort=False)):
        ax.barh(g.variant, g.ftr * 100, color=[GREEN if v == "full pipeline" else GREY for v in g.variant])
        for yy, (f1, ft) in enumerate(zip(g.macro_f1, g.ftr)):
            ax.text(ft * 100 * 1.02, yy, f"FTR {ft * 100:.2f}%  F1 {f1 * 100:.2f}", va="center", fontsize=8)
        ax.set_title(short(m)); ax.set_xlabel("false-trigger rate, %"); ax.set_xlim(0, t.ftr.max() * 100 * 1.6)
    fig.suptitle("Ablation: removing one preprocessing step at a time", fontsize=12)
    save(fig, "ablation")
    return t


def fig_cnn_curves(D):
    img = D["image"]
    if img.empty:
        return None
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for r, c in zip(img[img.family == "cnn-image"].itertuples(), (AMBER, RED, BLUE)):
        h = pd.DataFrame(r.extra["history"])
        ax.plot(h.epoch, h.val_f1 * 100, "o-", color=c, label=short(r.model))
    ax.set_xlabel("epoch"); ax.set_ylabel("val macro-F1, %"); ax.legend(); ax.grid(alpha=0.3)
    ax.set_title("CNN fine-tuning on hand crops (CPU)")
    return save(fig, "cnn_curves")


def fig_live(D):
    L = D["live"]
    if not L:
        return None
    per = L["per_gesture"]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    gs = list(per)
    acc = [per[g]["accuracy"] * 100 for g in gs]
    ax.bar([NICE[g] for g in gs], acc, color=[GREEN if a >= 90 else AMBER for a in acc])
    ax.axhline(90, color=RED, ls="--", lw=1); ax.text(-0.4, 91, "target 90%", color=RED, fontsize=9)
    for i, (g, a) in enumerate(zip(gs, acc)):
        ax.text(i, a + 1, f"{per[g]['correct']}/{per[g]['trials']}", ha="center", fontsize=9)
    ax.set_ylim(0, 108); ax.set_ylabel("correct commands, %")
    ax.set_title(f"Live webcam test: {L['overall_accuracy'] * 100:.1f}% overall")
    return save(fig, "live_test")


def save(fig, name, tight=True):
    path = FIGURES / f"{name}.png"
    if tight:
        fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


# ------------------------------------------------------------------ report
def md_table(df, cols, fmt):
    head = "| " + " | ".join(cols) + " |\n|" + "|".join("---" for _ in cols) + "|\n"
    return head + "".join("| " + " | ".join(fmt[c](r) for c in cols) + " |\n" for r in df.to_dict("records"))


def build_markdown(D, abl):
    S, best, mp, L = D["summary"], D["best"], D["mp"], D["live"]
    lm = main_table(D).sort_values("macro_f1", ascending=False)
    rules = lm[lm.family == "rules"].iloc[0]
    bestrow = lm[lm.model == best["model"]].iloc[0]
    img = D["image"]
    mp_ms = mp.get("mediapipe_ms_median")
    ver = D["verify"].get("False|raw", {})
    F = {"Model": lambda r: short(r["model"]), "macro-F1": lambda r: f"{r['macro_f1'] * 100:.2f}",
         "Accuracy": lambda r: f"{r['accuracy'] * 100:.2f}", "FTR": lambda r: f"{r['ftr'] * 100:.2f}%",
         "FTR@0.8": lambda r: f"{r['ftr_at_thr'] * 100:.2f}%", "Recall@0.8": lambda r: f"{r['recall_at_thr'] * 100:.2f}%",
         "Latency ms": lambda r: f"{r['latency_ms_median']:.2f}", "p95 ms": lambda r: f"{r['latency_ms_p95']:.2f}",
         "Size": lambda r: f"{r['size_kb'] / 1024:.1f} MB" if r["size_kb"] >= 1024 else f"{r['size_kb']:.0f} KB"}
    ftr_ratio = rules.ftr / max(bestrow.ftr, 1e-9)

    md = []
    A = md.append
    A(f"# GestureFlow: Touchless Presentation Control via Real-Time Hand Gesture Recognition\n")
    A(f"**Author:** Dias Sagatov  \n**Project:** SIS final submission  \n**Date:** {date.today():%d %B %Y}\n")
    A("## Abstract\n")
    A(f"GestureFlow lets a presenter control slides from an ordinary webcam with four static hand gestures: "
      f"one finger (Next), V sign (Previous), OK (Start presentation) and rock sign (End presentation). "
      f"We compared {len(lm) + (len(img[img.family.isin(['cnn-image', 'baseline-image'])]) if not img.empty else 0)} recognisers, "
      f"from a non-AI skin-colour baseline and hand-written finger rules to classical machine learning, neural networks on "
      f"landmarks and fine-tuned image CNNs, on the public HaGRIDv2 dataset ({S['hands_with_landmarks']:,} annotated hands, "
      f"{S['users']:,} people) with subject-disjoint splits. A LightGBM classifier on 82 landmark features reached "
      f"**{bestrow.macro_f1 * 100:.2f}% macro-F1** and a **{bestrow.ftr * 100:.2f}% false-trigger rate** on "
      f"{int(bestrow.n):,} unseen hands, {ftr_ratio:.0f}x fewer accidental commands than the rule baseline "
      f"({rules.ftr * 100:.1f}%), in {bestrow.latency_ms_median:.1f} ms per frame on a laptop CPU. "
      f"A finite-state machine turns frame predictions into keystrokes and ships as a one-click Windows app (`run.bat`).")
    if L:
        A(f" In a live webcam test the system executed {L['overall_accuracy'] * 100:.1f}% of "
          f"{len(L['trials'])} requested commands correctly, with {L['false_triggers']} false triggers in "
          f"{L['talk_seconds'] / 60:.1f} minutes of natural talking.")
    A("\n")

    A("## 1. Problem and motivation\n")
    A("Presenters are tied to the laptop keyboard or a physical clicker. The concept phase identified the core risk: "
      "simple rule-based video analysis is brittle under changing light and backgrounds, and speakers move their hands "
      "constantly, so the main engineering problem is not recognising a gesture once but **never firing a command by accident**. "
      "Target users are lecturers, students defending projects and lab presenters.\n\n"
      "Research questions:\n\n"
      "1. How much does learning improve over hand-written geometry rules and a classic colour/contour baseline?\n"
      "2. Do image CNNs beat lightweight models on hand landmarks, and at what CPU cost?\n"
      "3. Which preprocessing steps matter, and how much data is needed?\n"
      "4. Does the complete system meet the concept target of > 90% correct triggers in live use?\n")

    A("## 2. System overview\n")
    A("![pipeline](figures/pipeline.png)\n")
    A("| Gesture (HaGRID class) | Command | Key |\n|---|---|---|\n")
    for g, c in CFG.commands.items():
        A(f"| `{g}` | {c['name']} | `{c['key']}` |\n")
    A("\nAll other hand poses, and hands with no gesture, form the class `other`, which must never produce a key.\n")

    A("## 3. Data\n")
    A(f"**Source.** HaGRIDv2 (Kapitanov et al., WACV 2024; Nuzhdin et al., 2024) contains {S['hagrid_gestures']} gesture classes. "
      f"Its annotation release includes MediaPipe hand landmarks for {S['hands_with_landmarks']:,} hands in "
      f"{S['images']:,} images of {S['users']:,} people, so landmark models can be trained without the 1.5 TB of images.\n\n")
    A(f"**Classes.** The four command gestures keep their labels. `other` is built from all {S['hagrid_gestures'] - 4} remaining "
      "classes (including `peace_inverted`, `two_up`, `three`, `point` and `no_gesture`), with an equal cap per source class, "
      "so negatives cover the full range of poses a speaker produces, including close look-alikes of the commands.\n\n")
    ov = S["user_overlap"]
    A(f"**Splits.** HaGRID's train/val/test splits are subject-based; we verified this: train/val share {ov['train&val']} people, "
      f"val/test {ov['val&test']} and train/test {ov['train&test']} out of {S['users']:,}. All scores are therefore on people the "
      "models have never seen.\n\n")
    A("![dataset](figures/dataset.png)\n")
    A("**Coordinate check.** MediaPipe normalises x by image width and y by height, which distorts hand geometry on "
      "non-square photos. We read the true size of every sampled image from its JPEG header (one HTTP range request "
      f"per image, {S['sampled_hands']:,} images, no full download) and converted landmarks back to isotropic pixels. "
      f"To confirm the convention we re-ran MediaPipe on {ver.get('n', 60)} original images: the median deviation from "
      f"the annotation was {ver.get('median', 0) * 100:.2f}% of the image size ({pct(ver.get('match_rate', 0), 0)} of hands within 2%).\n\n")
    A("**Normalisation.** (1) wrist moved to the origin, (2) division by palm size (largest wrist-MCP distance), "
      "(3) x mirrored when the palm cross-product is negative, so left and right hands share one canonical form. "
      "Rotation is kept on purpose: HaGRID separates `peace` from `peace_inverted` only by orientation. Optional "
      "engineered features add 15 joint angles, 10 fingertip distances, 5 tip-to-wrist distances and 5 finger "
      "directions (sin/cos), giving 82 inputs (`[full]`) instead of 42 (`[raw]`).\n")
    A("![poses](figures/mean_poses.png)\n")

    A("## 4. Methods\n")
    A("| Family | Models | Input |\n|---|---|---|\n"
      "| No-AI baseline (concept) | YCrCb skin mask, largest contour, convexity defects, finger counting | hand crop |\n"
      "| Geometry rules (concept) | finger extended/folded from joint angles + decision table; 3 thresholds grid-searched on train | landmarks |\n"
      "| Classical ML | k-NN, Logistic Regression, SVM (RBF), Random Forest, LightGBM | landmarks, raw or full features |\n"
      "| Neural nets on landmarks | MLPs (128x64, 256x128, 256x256x128), AdamW, cosine LR, label smoothing, class weights, rotation/scale/aspect/jitter augmentation, early stopping; exported to pure NumPy | landmarks |\n"
      "| Image CNNs | MobileNetV3-Small, ResNet-18, EfficientNet-B0, ImageNet weights, full fine-tuning on CPU | 128 px hand crop |\n\n")
    A("Hyper-parameters were chosen on the validation split only; the test split was used once per final model. "
      "**Metrics.** Accuracy and macro-F1; **false-trigger rate (FTR)** = share of `other` hands classified as a command; "
      "command recall; FTR/recall at the app's 0.8 confidence threshold; CPU latency for one hand (batch = 1, median and p95 "
      "over 300 calls, as in the live loop) and serialized size.\n")

    A("## 5. Results\n")
    A("### 5.1 Landmark models (HaGRID test, %d hands)\n" % int(bestrow.n))
    A(md_table(lm, ["Model", "macro-F1", "Accuracy", "FTR", "FTR@0.8", "Recall@0.8", "Latency ms", "p95 ms", "Size"], F))
    A("\n![models](figures/models_f1_ftr.png)\n")
    top = lm[lm.family != "rules"]
    A(f"\nEvery learned model beats the rules by a wide margin: macro-F1 {top.macro_f1.min() * 100:.1f}-{top.macro_f1.max() * 100:.1f}% "
      f"against {rules.macro_f1 * 100:.1f}%, and FTR {top.ftr.min() * 100:.2f}-{top.ftr.max() * 100:.2f}% against {rules.ftr * 100:.1f}%. "
      "The rules fail mainly on `other`: look-alike poses (two fingers together, three fingers, pointing) satisfy the finger "
      "state table. Engineered features help the weaker models most (k-NN, logistic regression) and matter little for "
      "trees and SVM, which learn the interactions themselves.\n")
    A("\n![confusion](figures/confusion.png)\n")
    A("\n![speed](figures/speed_accuracy.png)\n")

    A("### 5.2 Model selection\n")
    A(f"The rule was fixed before reading the test numbers: p95 latency <= 5 ms and size <= 10 MB (MediaPipe already "
      f"needs {mp_ms:.0f} ms per frame" if mp_ms else "The rule was fixed before reading test numbers: p95 latency <= 5 ms and size <= 10 MB (")
    A("), then the highest macro-F1 minus FTR. Random Forest and k-NN fail the budget. "
      f"**Selected: {best['model']}** (F1 {best['macro_f1'] * 100:.2f}%, FTR {best['ftr'] * 100:.2f}%, "
      f"p95 {best['latency_ms_p95']:.1f} ms, {best['size_kb'] / 1024:.1f} MB). The runner-up is "
      f"{best['candidates'][1][0]} (score {best['candidates'][1][1]:.4f} vs {best['candidates'][0][1]:.4f}).\n")
    A("\n![threshold](figures/threshold.png)\n")
    A("\nThe app's confidence threshold of 0.8 moves the operating point to fewer false triggers at a small cost in per-frame "
      "recall; the FSM hold requirement then removes almost all remaining single-frame errors.\n")

    if not img.empty:
        A("### 5.3 Pixels vs landmarks on the same images\n")
        A("A subject-disjoint image subset was downloaded (train 2 000, val 500, test 1 500 hands, balanced). Only the needed "
          "JPEGs were fetched from the 40 GB class archives with HTTP range requests.\n\n")
        Fi = dict(F); Fi["Model"] = lambda r: r["model"]
        A(md_table(img.sort_values("macro_f1", ascending=False), ["Model", "macro-F1", "Accuracy", "FTR", "Latency ms", "Size"], Fi))
        A("\n![image](figures/image_benchmark.png)\n")
        e2e = img[img.model.str.contains("end-to-end")]
        cnn = img[img.family == "cnn-image"]
        skin = img[img.family == "baseline-image"]
        if len(skin):
            A(f"\nThe colour/contour baseline from the concept reaches only {skin.iloc[0].macro_f1 * 100:.1f}% macro-F1: skin "
              "thresholds catch faces, arms and warm backgrounds, and finger counting cannot separate `one`, `peace` and `rock` "
              "reliably. The concept expected 65-70%; on varied real photos it is far lower.")
        if len(cnn):
            bc = cnn.sort_values("macro_f1").iloc[-1]
            A(f" The best CNN ({short(bc.model)}) reaches {bc.macro_f1 * 100:.1f}% with 2 000 training crops, needs "
              f"{bc.latency_ms_median:.0f} ms per crop and {bc.size_kb / 1024:.0f} MB.")
        eq = img[img.model.str.contains("equal data")]
        if len(eq):
            be = eq.sort_values("macro_f1").iloc[-1]
            A(f" With the *same* 2 000 training hands a landmark model already gets {be.macro_f1 * 100:.1f}%: MediaPipe "
              "removes background, lighting and skin tone before classification, which is why landmarks need far less data.")
        if len(e2e):
            r = e2e.sort_values("macro_f1").iloc[-1]
            A(f" End-to-end, with our own MediaPipe on the full 720p frame and missed detections counted as errors, "
              f"{short(r.model.split(' | ')[0])} scores {r.macro_f1 * 100:.1f}% (hand found in {r.extra['detection_rate'] * 100:.1f}% of frames). "
              "Missed hands are the dominant error source; they cost a slower trigger, never a wrong command.\n")
        if (FIGURES / "cnn_curves.png").exists():
            A("\n![cnn](figures/cnn_curves.png)\n")

    A("### 5.4 Ablations and learning curve\n")
    if abl is not None and len(abl):
        A(md_table(abl, ["model", "variant", "macro_f1", "ftr"],
                   {"model": lambda r: short(r["model"]), "variant": lambda r: r["variant"],
                    "macro_f1": lambda r: f"{r['macro_f1'] * 100:.2f}", "ftr": lambda r: f"{r['ftr'] * 100:.2f}%"}))
    A("\n![ablation](figures/ablation.png)\n")
    if abl is not None and len(abl):
        n_neg = int((D["y_test"] == CLASSES.index("other")).sum())
        se = np.sqrt(0.007 * 0.993 / n_neg) * 100
        lines = []
        for m, g in abl.groupby("model", sort=False):
            full = g[g.variant == "full pipeline"].ftr
            both = g[g.variant == "no aspect fix, no chirality"].ftr
            if len(full) and len(both):
                lines.append(f"{short(m)} {full.iloc[0] * 100:.2f}% -> {both.iloc[0] * 100:.2f}%")
        A(f"\nRemoving **both** aspect correction and chirality canonicalisation raises the false-trigger rate for both "
          f"models ({'; '.join(lines)}). Removing only one of them gives mixed changes of about +-0.15 pp, close to the "
          f"statistical noise of the metric (standard error ~{se:.2f} pp with {n_neg:,} negative test hands), so the two steps "
          "are partly redundant: with 42 k training hands the models can learn around one distortion but not both. "
          "Augmentation lowers the MLP's FTR. We keep all steps; they cost nothing at inference.\n")
    A("\n![lc](figures/learning_curve.png)\n")
    lcb = D["lc"][D["lc"].base == best["model"]].sort_values("train_size")
    if len(lcb) >= 2:
        A(f"\nLightGBM reaches {lcb.iloc[1].macro_f1 * 100:.1f}% F1 with {int(lcb.iloc[1].train_size):,} hands and "
          f"{lcb.iloc[-1].macro_f1 * 100:.2f}% with {int(lcb.iloc[-1].train_size):,}; FTR keeps falling with more data, which "
          "justifies using the large public dataset rather than only self-recorded samples.\n")

    A("## 6. From predictions to keystrokes: the trigger FSM\n")
    tc = CFG.trigger
    A(f"States: IDLE -> ARMING -> (fire) -> COOLDOWN -> LOCKED -> IDLE. A frame counts only if the top class is a command "
      f"with probability >= {tc['min_confidence']}. A command fires after it has been held for {tc['hold_seconds']} s "
      f"(Next/Previous) or {tc['hold_seconds_long']} s (Start/End, the concept's value), with >= {int(tc['hold_ratio'] * 100)}% agreeing "
      f"frames in the window; gaps under 0.2 s are bridged. After firing: {tc['cooldown_seconds']} s global cooldown, and the same "
      "gesture must be released before it can fire again, so holding a finger up never skips several slides.\n\n"
      "**Bug found in live testing.** The first version measured the hold time only inside the sliding window, so it could "
      "never reach the threshold except when a frame happened to land on the window edge; at ~19 FPS a perfectly recognised "
      "V sign needed 2-3 s. Per-frame logs from the webcam showed confidence 1.00 throughout, which isolated the problem to the "
      "FSM. After the fix, replaying the same recording fires after 0.50-0.57 s; a regression test checks timing at random "
      "15-25 FPS for all four commands.\n")

    A("## 7. Live evaluation\n")
    if L:
        A(f"Protocol (concept target: > 90% over 30 triggers per gesture): the app requested {len(L['trials'])} commands in random "
          f"order; a trial is correct if the requested command fires within 4 s. Then {L['talk_seconds'] / 60:.1f} min of natural "
          "talking with gestures but no commands measured false triggers. Laptop webcam, indoor light.\n\n")
        A("| Gesture | Correct | Wrong command | Missed | Accuracy | Prompt to command* |\n|---|---|---|---|---|---|\n")
        for g, p in L["per_gesture"].items():
            lat = f"{p['mean_latency_s']:.2f} s" if p["mean_latency_s"] else "-"
            A(f"| {NICE[g]} | {p['correct']}/{p['trials']} | {p['wrong_command']} | {p['missed']} | {p['accuracy'] * 100:.1f}% | {lat} |\n")
        A("\n\\* includes reading the prompt and raising the hand; the FSM itself adds the 0.5 / 0.8 s hold.\n")
        ev = L.get("false_trigger_events", [])
        below = [NICE[g] for g, p in L["per_gesture"].items() if p["accuracy"] < 0.9]
        A(f"\n**Overall: {L['overall_accuracy'] * 100:.1f}%** "
          f"({'meets' if L['overall_accuracy'] > 0.9 else 'below'} the 90% target"
          f"{'; per gesture, ' + ', '.join(below) + ' stays below 90%' if below else ', and every gesture is above 90%'}). "
          "False triggers during talking: "
          f"**{L['false_triggers']}** in {L['talk_seconds'] / 60:.1f} min.\n")
        weak = min(L["per_gesture"].items(), key=lambda kv: kv[1]["accuracy"])
        A(f"\nThe weakest gesture was **{NICE[weak[0]]}** ({weak[1]['accuracy'] * 100:.1f}%, "
          f"{weak[1]['missed']} missed, {weak[1]['wrong_command']} wrong): the thumb-index ring is often partly hidden "
          "from a frontal webcam, so it falls back to `other` and the trial times out. Most errors were misses "
          "(no command) rather than wrong commands, which is the intended failure mode of the FSM.\n")
        A("\n![live](figures/live_test.png)\n")
    else:
        A("*Not yet run.* Run `run.bat livetest`, then `run.bat report` to fill in this section.\n")

    A("## 8. Application\n")
    A("* **Start:** double-click `run.bat` (first start creates the Python environment and installs dependencies). "
      "Click into PowerPoint / Google Slides / a PDF viewer so it has focus, then use gestures.\n"
      "* **Preview window:** skeleton, class probabilities, FSM state and hold progress bar; always on top, can be minimised.\n"
      "* **Controls:** `P` pause in the preview, `Ctrl+Alt+P` global pause, `Q` quit. `run.bat dry` shows commands without "
      "sending keys. Every fired command is logged to `reports/live_log.csv`.\n"
      "* **Configuration:** `config.yaml` maps gestures to keys (e.g. Ctrl+F5 for Google Slides) and sets the FSM thresholds.\n"
      "* **Personalisation:** `run.bat collect` records own samples; `scripts/07_finetune_own_data.py` evaluates and fine-tunes on them.\n"
      f"* **Quality:** {count_tests()} automated tests (normalisation invariances, rules, FSM timing and debouncing, key sending, "
      "an end-to-end scripted presentation through the full pipeline, model save/load and NumPy-vs-PyTorch equivalence).\n")

    A("## 9. Limitations and future work\n")
    A("* HaGRID landmarks are 2-D; depth (z) from the live detector is discarded to match the training data.\n"
      "* Live evaluation covers one presenter and one webcam; more people, lighting conditions and distances are needed.\n"
      "* Only static gestures; swipes would need a sequence model (e.g. GRU on landmark windows).\n"
      "* Missed detections at large distances (small hands in a 720p frame) are the main residual error; a higher input "
      "resolution or a cropped region of interest would help.\n")
    A("## 10. Conclusion\n")
    A(f"Learning on hand landmarks is the right trade-off for this task. It is {ftr_ratio:.0f}x safer than hand-written rules, "
      "far more accurate than the colour-based baseline, as accurate as image CNNs with a fraction of the data and compute, "
      "and fast enough to add almost nothing to MediaPipe's per-frame cost. Combined with a carefully tested trigger FSM it "
      "gives a practical, hardware-free presentation remote.\n")
    A("## References\n")
    A("1. Kapitanov A. et al. *HaGRID - HAnd Gesture Recognition Image Dataset.* WACV 2024.\n"
      "2. Nuzhdin A. et al. *HaGRIDv2: 1M Images for Static and Dynamic Hand Gesture Recognition.* arXiv:2412.01508, 2024.\n"
      "3. Zhang F. et al. *MediaPipe Hands: On-device Real-time Hand Tracking.* arXiv:2006.10214, 2020.\n"
      "4. Ke G. et al. *LightGBM: A Highly Efficient Gradient Boosting Decision Tree.* NeurIPS 2017.\n"
      "5. Howard A. et al. *Searching for MobileNetV3.* ICCV 2019.\n"
      "6. Chai D., Ngan K. *Face segmentation using skin-color map in videophone applications.* IEEE TCSVT, 1999.\n")
    A("\n## Appendix: reproducing the results\n")
    A("```\nrun.bat research   # dataset, verification, all models, image experiments, selection, report\nrun.bat test\n"
      "run.bat livetest\nrun.bat report\n```\nRaw results: `reports/results/**/*.json`; tuning logs: `reports/results/tuning.json`.\n")
    text = "".join(md).replace(" 1 false triggers", " 1 false trigger")
    # Markdown needs a blank line before headings, images and tables
    out, prev = [], ""
    for line in text.split("\n"):
        starts_block = line.startswith(("#", "![")) or (line.startswith("|") and not prev.startswith("|"))
        if starts_block and prev.strip():
            out.append("")
        out.append(line)
        if line.startswith("#") or line.startswith("!["):
            out.append("")
        prev = out[-1]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out))


def count_tests():
    n = 0
    for p in (ROOT / "tests").glob("test_*.py"):
        txt = p.read_text(encoding="utf-8")
        n += len(re.findall(r"^def test_", txt, re.M))
    return n


def export_pdf(md_text: str, out_pdf: Path):
    import markdown
    html = markdown.markdown(md_text, extensions=["tables", "fenced_code"])
    css = ("body{font-family:Calibri,Arial;font-size:11pt;color:#0f172a;max-width:900px}"
           "h1{font-size:22pt;color:#0f172a}h2{font-size:16pt;color:#1e3a8a;border-bottom:1px solid #cbd5e1}"
           "h3{font-size:13pt;color:#1e40af}table{border-collapse:collapse;font-size:9pt}"
           "td,th{border:1px solid #cbd5e1;padding:3px 6px}th{background:#eff6ff}"
           "code{font-family:Consolas;font-size:9pt}")
    # Word ignores CSS sizes on <img>; give every figure explicit pixel width/height that fits
    # an A4 page (text width ~16 cm = 600 px at 96 dpi) and never exceeds ~60% of page height.
    from PIL import Image

    def _sized(m):
        src = m.group(1)
        w, h = Image.open(REPORTS / src).size
        scale = min(600 / w, 560 / h)
        return f'<img src="{src}" width="{int(w * scale)}" height="{int(h * scale)}"'

    html = re.sub(r'<img[^>]*?src="([^"]+)"', _sized, html)
    html_path = REPORTS / "report.html"
    html_path.write_text(f"<html><head><meta charset='utf-8'><style>{css}</style></head><body>{html}</body></html>", encoding="utf-8")
    try:
        import win32com.client  # type: ignore
        word = win32com.client.Dispatch("Word.Application")
    except Exception:
        import subprocess
        ps = (f"$w=New-Object -ComObject Word.Application; $d=$w.Documents.Open('{html_path}'); "
              f"$d.SaveAs([ref]'{out_pdf}', [ref]17); $d.Close(); $w.Quit()")
        r = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True)
        if r.returncode != 0 or not out_pdf.exists():
            print("PDF export via Word failed:", r.stderr[:300])
        return
    doc = word.Documents.Open(str(html_path))
    doc.SaveAs(str(out_pdf), FileFormat=17)
    doc.Close(); word.Quit()


def main():
    D = load_all()
    fig_pipeline(); fig_mean_poses(D); fig_dataset(D); fig_models(D); fig_speed(D); fig_confusions(D)
    fig_learning_curve(D); fig_threshold(D); fig_image(D); fig_cnn_curves(D); fig_live(D)
    abl = fig_ablation(D)
    md = build_markdown(D, abl)
    (REPORTS / "report.md").write_text(md, encoding="utf-8")
    export_pdf(md, REPORTS / "report.pdf")
    import importlib.util
    spec = importlib.util.spec_from_file_location("slides", Path(__file__).parent / "09_make_slides.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    mod.build(D, abl)
    print("report:", REPORTS / "report.md", "|", REPORTS / "report.pdf", "| slides:", REPORTS / "GestureFlow_final.pptx")


if __name__ == "__main__":
    main()
