"""Build an editable PowerPoint report from a completed training run."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

INK = "17241D"
GREEN = "1F6549"
MINT = "E5F0E8"
YELLOW = "F2C94C"
WHITE = "FFFFFF"
MUTED = "65736A"


def add_text(
    slide,
    value: str,
    x: float,
    y: float,
    width: float,
    height: float,
    size: int = 18,
    color: str = INK,
    bold: bool = False,
    align=PP_ALIGN.LEFT,
) -> None:
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(width), Inches(height))
    frame = box.text_frame
    frame.clear()
    frame.word_wrap = True
    frame.margin_left = Inches(0.02)
    frame.margin_right = Inches(0.02)
    frame.margin_top = Inches(0.02)
    frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    for index, line in enumerate(value.split("\n")):
        paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        paragraph.text = line
        paragraph.alignment = align
        paragraph.font.name = "Aptos"
        paragraph.font.size = Pt(size)
        paragraph.font.bold = bold
        paragraph.font.color.rgb = RGBColor.from_string(color)


def add_bullets(slide, lines: list[str], x: float, y: float, width: float, height: float) -> None:
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(width), Inches(height))
    frame = box.text_frame
    frame.clear()
    frame.word_wrap = True
    frame.margin_left = Inches(0.05)
    for index, line in enumerate(lines):
        paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        paragraph.text = line
        paragraph.level = 0
        paragraph.font.name = "Aptos"
        paragraph.font.size = Pt(19)
        paragraph.font.color.rgb = RGBColor.from_string(INK)
        paragraph.space_after = Pt(14)


def add_picture_fit(slide, path: Path, x: float, y: float, width: float, height: float) -> None:
    with Image.open(path) as image:
        image_width, image_height = image.size
    ratio = min(width / image_width, height / image_height)
    fitted_width, fitted_height = image_width * ratio, image_height * ratio
    slide.shapes.add_picture(
        str(path), Inches(x + (width - fitted_width) / 2),
        Inches(y + (height - fitted_height) / 2),
        width=Inches(fitted_width), height=Inches(fitted_height),
    )


def new_slide(presentation: Presentation, title: str, page: int):
    slide = presentation.slides.add_slide(presentation.slide_layouts[6])
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = RGBColor.from_string("F8FAF7")
    add_text(slide, title, 0.65, 0.35, 11.8, 0.6, 27, INK, True)
    rule = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(0.65), Inches(1.05), Inches(0.75), Inches(0.07)
    )
    rule.fill.solid()
    rule.fill.fore_color.rgb = RGBColor.from_string(YELLOW)
    rule.line.fill.background()
    add_text(slide, f"BANANA RIPENESS  /  {page:02d}", 0.65, 7.12, 12, 0.2, 9, MUTED)
    return slide


def read_metrics(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, default=Path("outputs/residual_run"))
    parser.add_argument("--baseline-metrics", type=Path, default=Path("outputs/metrics.csv"))
    parser.add_argument("--data", type=Path, default=Path("roboflow"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    run_dir = args.run_dir
    with (run_dir / "run_summary.json").open() as file:
        summary = json.load(file)
    with (run_dir / "run_config.json").open() as file:
        config = json.load(file)
    baseline = read_metrics(args.baseline_metrics)
    baseline_best = max(
        (float(row["validation_accuracy"]) for row in baseline), default=float("nan")
    )
    failures = read_metrics(run_dir / "top_failure_cases.csv")
    frequent_errors = Counter(
        (row["true_label"], row["predicted_label"])
        for row in failures if row["true_label"] != row["predicted_label"]
    )
    hardest_pair = frequent_errors.most_common(1)
    weakest_class = min(
        summary["validation_class_metrics"].items(), key=lambda item: item[1]["f1"]
    )

    presentation = Presentation()
    presentation.slide_width = Inches(13.333)
    presentation.slide_height = Inches(7.5)

    cover = presentation.slides.add_slide(presentation.slide_layouts[6])
    cover.background.fill.solid()
    cover.background.fill.fore_color.rgb = RGBColor.from_string(GREEN)
    add_text(cover, "BANANA\nRIPENESS", 0.8, 1.2, 6.1, 2.0, 42, WHITE, True)
    add_text(cover, "Residual CNN  /  Training & failure analysis", 0.85, 3.45, 6.0, 0.8, 21, "E5F0E8")
    add_text(cover, f"Best checkpoint: epoch {summary['best_epoch']}", 0.85, 5.65, 5.8, 0.4, 15, WHITE)
    image_candidates = sorted((args.data / "train" / "ripe").glob("*"))
    image_candidates = [path for path in image_candidates if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}]
    if image_candidates:
        add_picture_fit(cover, image_candidates[0], 7.3, 0.75, 5.3, 5.9)

    slide = new_slide(presentation, "Dataset & reference point", 2)
    counts = config.get("train_class_counts", {})
    add_text(slide, f"{sum(counts.values()):,}", 0.8, 1.45, 3.4, 0.8, 37, GREEN, True)
    add_text(slide, "training images", 0.8, 2.18, 3.4, 0.4, 16, MUTED)
    add_text(slide, f"{len(summary['class_names'])}", 4.65, 1.45, 2.5, 0.8, 37, GREEN, True)
    add_text(slide, "folder-labeled classes", 4.65, 2.18, 4.0, 0.4, 16, MUTED)
    add_text(slide, "Class balance", 0.8, 3.05, 3.0, 0.45, 20, INK, True)
    add_bullets(slide, [f"{name}: {count:,}" for name, count in sorted(counts.items(), key=lambda item: item[1], reverse=True)], 0.8, 3.55, 5.1, 2.75)
    reference = f"{baseline_best:.1%}" if baseline else "not available"
    add_text(slide, "Baseline best validation accuracy", 7.0, 3.25, 5.2, 0.45, 16, MUTED)
    add_text(slide, reference, 7.0, 3.75, 4.5, 0.85, 36, GREEN, True)
    add_text(slide, "Existing baseline metrics.csv", 7.0, 4.62, 5.0, 0.35, 13, MUTED)

    slide = new_slide(presentation, "Architecture: compact residual CNN", 3)
    add_bullets(slide, [
        "Six two-convolution residual blocks; widths 16 → 32 → 64 → 128",
        "Batch normalization and GELU activations throughout the feature extractor",
        "Identity shortcuts preserve a direct path for gradients; projection shortcuts change width/resolution",
        "Global average pooling, dropout (0.3), and a six-class linear head",
    ], 0.85, 1.5, 6.2, 4.9)
    stages = [("Stem", 16), ("Stage 1", 16), ("Stage 2", 32), ("Stage 3", 64), ("Stage 4", 128), ("Pool + head", 6)]
    for index, (label, channels) in enumerate(stages):
        x = 7.2 + (index % 2) * 2.65
        y = 1.65 + (index // 2) * 1.45
        shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(2.2), Inches(0.85))
        shape.fill.solid()
        shape.fill.fore_color.rgb = RGBColor.from_string(MINT if index % 2 == 0 else "FFF3C4")
        shape.line.color.rgb = RGBColor.from_string(GREEN)
        add_text(slide, f"{label}\n{channels} channels", x + 0.08, y + 0.08, 2.05, 0.67, 14, INK, True, PP_ALIGN.CENTER)
    add_text(slide, "Each residual block adds its transformed features to an identity or 1×1 projected shortcut.", 7.2, 6.2, 5.1, 0.55, 13, MUTED)

    slide = new_slide(presentation, "Augmentation & optimization", 4)
    add_text(slide, "DATA REGULARIZATION", 0.85, 1.45, 5.3, 0.4, 14, GREEN, True)
    add_bullets(slide, [
        "Horizontal flip and ±12° rotation",
        "Brightness, contrast, and color jitter",
        "Random Erasing (25% probability)",
        "Batch-level Mixup (α = 0.2)",
        "Dropout 0.3 and cross-entropy label smoothing 0.05",
    ], 0.85, 1.95, 5.6, 4.5)
    add_text(slide, "OPTIMIZATION", 6.9, 1.45, 5.3, 0.4, 14, GREEN, True)
    add_bullets(slide, [
        "AdamW, learning rate 1e-3, weight decay 0.01",
        "Two-epoch linear warmup, then cosine decay",
        "Global gradient norm clipped to 1.0",
        "Early stopping on validation loss; best checkpoint reloaded",
        f"Seed {config['seed']}  /  {config['device']}  /  {config['epochs']} max epochs",
    ], 6.9, 1.95, 5.6, 4.5)

    slide = new_slide(presentation, "Evaluation", 5)
    metrics = [
        ("Baseline validation", reference),
        ("Residual validation", f"{summary['validation_accuracy']:.1%}"),
        ("Residual test", f"{summary['test_accuracy']:.1%}" if summary["test_accuracy"] is not None else "n/a"),
    ]
    for index, (label, value) in enumerate(metrics):
        x = 0.8 + index * 4.15
        shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(1.7), Inches(3.55), Inches(1.75))
        shape.fill.solid()
        shape.fill.fore_color.rgb = RGBColor.from_string(MINT if index != 1 else "FFF3C4")
        shape.line.fill.background()
        add_text(slide, value, x + 0.15, 1.9, 3.25, 0.8, 35, GREEN, True, PP_ALIGN.CENTER)
        add_text(slide, label, x + 0.15, 2.75, 3.25, 0.4, 15, INK, False, PP_ALIGN.CENTER)
    add_text(slide, f"Best checkpoint: epoch {summary['best_epoch']}  |  validation loss {summary['validation_loss']:.3f}  |  test loss {summary['test_loss']:.3f}" if summary["test_loss"] is not None else f"Best checkpoint: epoch {summary['best_epoch']}  |  validation loss {summary['validation_loss']:.3f}", 0.9, 4.05, 11.5, 0.45, 17, INK, True)
    add_text(slide, "Accuracy is reported on the provided folder splits. Compare validation values to the original baseline; test results are held out from model selection.", 0.9, 4.75, 11.4, 0.8, 16, MUTED)
    add_picture_fit(slide, run_dir / "learning_curves.png", 2.3, 5.45, 8.6, 1.35)

    slide = new_slide(presentation, "Where the model struggles", 6)
    failure_plot = run_dir / "top_failure_cases.png"
    if failure_plot.exists():
        add_picture_fit(slide, failure_plot, 0.7, 1.45, 8.2, 4.95)
    if hardest_pair:
            (true_label, predicted_label), count = hardest_pair[0]
            pair_text = f"Most repeated wrong pair in top 20: {true_label} -> {predicted_label} ({count} cases)."
    else:
        pair_text = "Top-20 highest-loss examples contain no repeated wrong-label pair."
    add_text(slide, "Observed in review", 9.1, 1.55, 3.5, 0.4, 20, GREEN, True)
    add_text(slide, pair_text, 9.1, 2.05, 3.4, 1.35, 16, INK)
    add_text(slide, f"Lowest validation F1: {weakest_class[0]} ({weakest_class[1]['f1']:.1%}); only {counts.get(weakest_class[0], 0)} training images.", 9.1, 3.45, 3.4, 1.0, 15, INK)
    add_text(slide, "The hardest images are dominated by rotten/overripe and overripe/ripe boundary errors. Their color and spotting cues vary continuously; several are noisy or tightly cropped, hiding context. The rare unripe class has little validation coverage. Treat these as likely visual ambiguity, not confirmed label errors.", 9.1, 4.55, 3.4, 1.75, 13, MUTED)

    output = args.output or run_dir / "model_upgrade.pptx"
    output.parent.mkdir(parents=True, exist_ok=True)
    presentation.save(output)
    print(f"saved presentation to {output}")


if __name__ == "__main__":
    main()