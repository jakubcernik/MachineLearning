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


def read_summary(run_dir: Path) -> dict:
    summary_path = run_dir / "run_summary.json"
    return json.loads(summary_path.read_text()) if summary_path.exists() else {}


def add_table(
    slide,
    headers: list[str],
    rows: list[list[str]],
    x: float,
    y: float,
    widths: list[float],
    row_height: float,
) -> None:
    table = slide.shapes.add_table(
        len(rows) + 1, len(headers), Inches(x), Inches(y),
        Inches(sum(widths)), Inches(row_height * (len(rows) + 1)),
    ).table
    for column, width in enumerate(widths):
        table.columns[column].width = Inches(width)
    for row_index, values in enumerate([headers, *rows]):
        table.rows[row_index].height = Inches(row_height)
        for column, value in enumerate(values):
            cell = table.cell(row_index, column)
            cell.text = value
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = Inches(0.08)
            cell.margin_right = Inches(0.08)
            cell.fill.solid()
            cell.fill.fore_color.rgb = RGBColor.from_string(
                GREEN if row_index == 0 else MINT if row_index % 2 else WHITE
            )
            for paragraph in cell.text_frame.paragraphs:
                paragraph.font.name = "Aptos"
                paragraph.font.size = Pt(12 if row_index else 13)
                paragraph.font.bold = row_index == 0
                paragraph.font.color.rgb = RGBColor.from_string(
                    WHITE if row_index == 0 else INK
                )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, default=Path("outputs/ce_rank_mae"))
    parser.add_argument("--reference-run-dir", type=Path, default=Path("outputs/residual_run"))
    parser.add_argument("--weighted-run-dir", type=Path, default=Path("outputs/weighted_ce"))
    parser.add_argument("--ordinal-run-dir", type=Path, default=Path("outputs/ordinal_run"))
    parser.add_argument("--data", type=Path, default=Path("roboflow"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    run_dir = args.run_dir
    summary = read_summary(run_dir)
    config = json.loads((run_dir / "run_config.json").read_text())
    reference_summary = read_summary(args.reference_run_dir)
    weighted_summary = read_summary(args.weighted_run_dir)
    ordinal_summary = read_summary(args.ordinal_run_dir)
    counts = config.get("train_class_counts", {})

    def image_count(split: str) -> int:
        split_dir = args.data / split
        return sum(
            path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
            for path in split_dir.rglob("*")
        ) if split_dir.exists() else 0

    validation_count = image_count("valid") or image_count("validation")
    test_count = image_count("test")
    failures = read_metrics(run_dir / "top_failure_cases.csv")
    frequent_errors = Counter(
        (row["true_label"], row["predicted_label"])
        for row in failures if row["true_label"] != row["predicted_label"]
    )
    hardest_pair = frequent_errors.most_common(1)
    weakest_class = min(
        summary.get("validation_class_metrics", {}).items(),
        key=lambda item: item[1]["f1"],
        default=("unavailable", {"f1": 0.0}),
    )
    baseline_rank = reference_summary.get("rank_metrics_by_decoder", {}).get("argmax", {})
    weighted_class_f1 = weighted_summary.get("validation_class_metrics", {})

    presentation = Presentation()
    presentation.slide_width = Inches(13.333)
    presentation.slide_height = Inches(7.5)

    cover = presentation.slides.add_slide(presentation.slide_layouts[6])
    cover.background.fill.solid()
    cover.background.fill.fore_color.rgb = RGBColor.from_string(GREEN)
    add_text(cover, "BANANA\nRIPENESS", 0.8, 1.05, 6.1, 2.0, 42, WHITE, True)
    add_text(cover, "Ordinal image classification\nMethod, ablations & evaluation", 0.85, 3.2, 6.0, 1.0, 22, "E5F0E8")
    add_text(cover, "Project defense  /  approximately 7-10 minutes", 0.85, 5.85, 6.2, 0.4, 15, WHITE)
    image_candidates = sorted((args.data / "train" / "ripe").glob("*"))
    image_candidates = [path for path in image_candidates if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}]
    if image_candidates:
        add_picture_fit(cover, image_candidates[0], 7.3, 0.65, 5.3, 6.0)

    slide = new_slide(presentation, "Problem setup", 2)
    split_cards = [
        ("TRAIN", f"{image_count('train'):,}", "model fitting"),
        ("VALIDATION", f"{validation_count:,}", "checkpoint selection"),
        ("TEST", f"{test_count:,}", "final holdout"),
    ]
    for index, (label, value, caption) in enumerate(split_cards):
        x = 0.75 + index * 4.15
        shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(1.45), Inches(3.55), Inches(1.35))
        shape.fill.solid()
        shape.fill.fore_color.rgb = RGBColor.from_string(MINT if index != 1 else "FFF3C4")
        shape.line.fill.background()
        add_text(slide, label, x + 0.15, 1.55, 3.25, 0.25, 12, MUTED, True, PP_ALIGN.CENTER)
        add_text(slide, value, x + 0.15, 1.82, 3.25, 0.55, 30, GREEN, True, PP_ALIGN.CENTER)
        add_text(slide, caption, x + 0.15, 2.38, 3.25, 0.25, 12, INK, False, PP_ALIGN.CENTER)
    add_text(slide, "Six exclusive folder labels", 0.85, 3.25, 5.0, 0.4, 21, GREEN, True)
    add_bullets(slide, [
        "freshunripe  →  unripe  →  freshripe  →  ripe  →  overripe  →  rotten",
        "Training counts range from 133 unripe to 1,340 rotten images.",
        "The rank treats adjacent stages as equally spaced; it is not a physical ripeness measurement.",
    ], 0.85, 3.75, 11.6, 2.55)

    slide = new_slide(presentation, "Architecture & tensor dimensions", 3)
    blocks = [
        ("01  Input", "[B, 3, 96, 96]"),
        ("02  Stem conv / BN / GELU", "[B, 16, 96, 96]"),
        ("03  Residual block, 16", "[B, 16, 96, 96]"),
        ("04  Two blocks, 32", "[B, 32, 48, 48]"),
        ("05  Two blocks, 64", "[B, 64, 24, 24]"),
        ("06  Residual block, 128", "[B, 128, 12, 12]"),
        ("07  Global average pool", "[B, 128, 1, 1] → [B, 128]"),
        ("08  Dropout + linear", "[B, 6] logits"),
    ]
    for index, (title, shape_text) in enumerate(blocks):
        column, row = index % 4, index // 4
        x, y = 0.65 + column * 3.15, 1.55 + row * 2.05
        shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(2.75), Inches(1.25))
        shape.fill.solid()
        shape.fill.fore_color.rgb = RGBColor.from_string(MINT if index % 2 == 0 else "FFF3C4")
        shape.line.color.rgb = RGBColor.from_string(GREEN)
        add_text(slide, title, x + 0.1, y + 0.12, 2.55, 0.38, 13, GREEN, True, PP_ALIGN.CENTER)
        add_text(slide, shape_text, x + 0.08, y + 0.55, 2.6, 0.48, 13, INK, False, PP_ALIGN.CENTER)
    add_text(slide, "Read 01 → 08. Downsampling residual blocks use stride 2 and a 1×1 projection on the skip path.", 0.8, 6.0, 11.8, 0.6, 15, MUTED)

    slide = new_slide(presentation, "Loss choices: what the targets mean", 4)
    loss_cards = [
        (
            "CROSS-ENTROPY  /  USED",
            "L = -log p(y)\n\nOne mutually exclusive class per image. Standard categorical objective; wrong classes are not inherently ordered.",
            MINT,
        ),
        (
            "FOCAL  /  NOT RUN",
            "FL = -(1 - p_t)^γ log(p_t)\n\nReduces easy-example influence. Could emphasize hard minority cases, but also noisy or ambiguous labels.",
            "FFF3C4",
        ),
        (
            "BCE WITH LOGITS  /  ORDINAL RUN",
            "Five cumulative thresholds\n\nt_k = 1[y > k]. BCEWithLogitsLoss scores each threshold; this is not six independent binary labels.",
            MINT,
        ),
    ]
    for index, (title, body, fill) in enumerate(loss_cards):
        x = 0.65 + index * 4.15
        shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(1.5), Inches(3.75), Inches(3.65))
        shape.fill.solid()
        shape.fill.fore_color.rgb = RGBColor.from_string(fill)
        shape.line.color.rgb = RGBColor.from_string(GREEN)
        add_text(slide, title, x + 0.15, 1.72, 3.45, 0.55, 15, GREEN, True)
        add_text(slide, body, x + 0.15, 2.4, 3.45, 2.45, 16, INK)
    add_text(slide, "The selected high-performing recipe uses label-smoothed CE (ε = 0.05) plus Mixup. Ordinal BCE was tested, not assumed superior.", 0.8, 5.65, 11.8, 0.75, 17, INK, True)

    slide = new_slide(presentation, "Training mode vs evaluation mode", 5)
    add_text(slide, "TRAINING  /  model.train()", 0.8, 1.5, 5.4, 0.45, 20, GREEN, True)
    add_bullets(slide, [
        "Dropout is active; BatchNorm updates running statistics.",
        "Forward pass → loss → backward gradients → optimizer update.",
        "Augmentation and Mixup are applied to training batches.",
        "Gradient clipping limits the global norm to 1.0.",
    ], 0.8, 2.05, 5.55, 3.6)
    add_text(slide, "EVALUATION  /  model.eval()", 6.85, 1.5, 5.5, 0.45, 20, GREEN, True)
    add_bullets(slide, [
        "Dropout is disabled; BatchNorm uses stored running statistics.",
        "No optimizer step or parameter update is performed.",
        "Evaluation runs under torch.no_grad() to avoid storing gradients.",
        "Important: eval() changes module behavior; no_grad() controls autograd. They are separate switches.",
    ], 6.85, 2.05, 5.65, 3.85)
    add_text(slide, "Validation rank MAE selects checkpoints; the test split stays out of that selection loop.", 0.85, 6.15, 11.7, 0.4, 16, MUTED, True)

    slide = new_slide(presentation, "Ablation study", 6)
    base_rank = reference_summary.get("rank_metrics_by_decoder", {}).get("argmax", {})
    weighted_unripe = weighted_class_f1.get("unripe", {}).get("f1")
    weighted_note = f"Macro-F1 {weighted_summary.get('validation_macro_f1', 0):.1%}; unripe F1 {weighted_unripe:.1%}" if weighted_unripe is not None else "Class-weighting comparison"
    ablation_rows = [
        [
            "CE + argmax",
            f"{base_rank.get('validation_rank_mae', float('nan')):.3f}",
            f"{base_rank.get('test_rank_mae', float('nan')):.3f}",
            f"{reference_summary.get('test_accuracy', float('nan')):.1%}",
            "Reference; best validation exact accuracy",
        ],
        [
            "Weighted CE",
            "n/r",
            "n/r",
            f"{weighted_summary.get('test_accuracy', float('nan')):.1%}",
            weighted_note,
        ],
        [
            "Ordinal BCE",
            f"{ordinal_summary.get('validation_rank_mae', float('nan')):.3f}",
            f"{ordinal_summary.get('test_rank_mae', float('nan')):.3f}",
            f"{ordinal_summary.get('test_accuracy', float('nan')):.1%}",
            f"Within-one test {ordinal_summary.get('test_within_one_accuracy', 0):.1%}; lower exact accuracy",
        ],
        [
            "CE median + MAE select",
            f"{summary.get('validation_rank_mae', float('nan')):.3f}",
            f"{summary.get('test_rank_mae', float('nan')):.3f}",
            f"{summary.get('test_accuracy', float('nan')):.1%}",
            "Test MAE improves; validation MAE slightly higher",
        ],
    ]
    add_table(
        slide,
        ["Variant", "Val rank MAE", "Test rank MAE", "Test accuracy", "Readout"],
        ablation_rows,
        0.65,
        1.55,
        [2.4, 1.65, 1.65, 1.7, 4.6],
        0.72,
    )
    add_text(slide, "Matched settings: seed 42, same folder splits, 96×96 inputs, batch 64, 12 epochs on MPS. Single run per variant; exploratory, not a significance test.", 0.8, 6.0, 11.7, 0.68, 14, MUTED)

    slide = new_slide(presentation, "Evaluation: rank error first", 7)
    baseline_val_mae = base_rank.get("validation_rank_mae", float("nan"))
    baseline_test_mae = base_rank.get("test_rank_mae", float("nan"))
    rank_metrics = [
        ("Validation rank MAE", f"{summary.get('validation_rank_mae', float('nan')):.3f}", f"argmax reference {baseline_val_mae:.3f}"),
        ("Test rank MAE", f"{summary.get('test_rank_mae', float('nan')):.3f}", f"argmax reference {baseline_test_mae:.3f}"),
        ("Test within one stage", f"{summary.get('test_within_one_accuracy', 0):.1%}", "secondary tolerance metric"),
    ]
    for index, (label, value, note) in enumerate(rank_metrics):
        x = 0.75 + index * 4.15
        shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(1.65), Inches(3.55), Inches(1.85))
        shape.fill.solid()
        shape.fill.fore_color.rgb = RGBColor.from_string("FFF3C4" if index < 2 else MINT)
        shape.line.fill.background()
        add_text(slide, label, x + 0.15, 1.78, 3.25, 0.35, 14, MUTED, True, PP_ALIGN.CENTER)
        add_text(slide, value, x + 0.15, 2.12, 3.25, 0.75, 34, GREEN, True, PP_ALIGN.CENTER)
        add_text(slide, note, x + 0.15, 2.91, 3.25, 0.35, 12, INK, False, PP_ALIGN.CENTER)
    add_text(slide, "Exact accuracy (secondary): validation " + f"{summary.get('validation_accuracy', 0):.1%}; test {summary.get('test_accuracy', 0):.1%}.", 0.85, 3.95, 11.5, 0.42, 18, INK, True)
    add_text(slide, "Rank MAE = mean absolute difference in class steps. It assumes equal spacing between adjacent labels; it is not measured physical ripeness distance.", 0.85, 4.48, 11.5, 0.62, 15, MUTED)
    add_picture_fit(slide, run_dir / "learning_curves.png", 2.0, 5.1, 9.2, 1.75)

    slide = new_slide(presentation, "Failure analysis", 8)
    failure_plot = run_dir / "top_failure_cases.png"
    if failure_plot.exists():
        add_picture_fit(slide, failure_plot, 0.65, 1.4, 8.0, 4.95)
    if hardest_pair:
        (true_label, predicted_label), error_count = hardest_pair[0]
        pair_text = f"Most common wrong pair in top-20 loss cases: {true_label} → {predicted_label} ({error_count})."
    else:
        pair_text = "See top_failure_cases.csv for the highest-loss validation samples."
    weakest_name, weakest_metrics = weakest_class
    add_text(slide, "What the model confuses", 8.85, 1.5, 3.75, 0.45, 19, GREEN, True)
    add_text(slide, pair_text, 8.85, 2.05, 3.75, 1.15, 15, INK)
    add_text(slide, f"Weakest validation class: {weakest_name}, F1 {weakest_metrics['f1']:.1%}. Only 31 unripe validation images.", 8.85, 3.45, 3.75, 1.0, 15, INK)
    add_text(slide, "Visual review points to adjacent maturity stages, continuous spotting/color changes, tight crops, and image noise. These suggest ambiguity; they do not prove label errors.", 8.85, 4.7, 3.75, 1.45, 14, MUTED)

    slide = new_slide(presentation, "Defense takeaways", 9)
    add_bullets(slide, [
        "The task has an ordinal interpretation, so rank MAE is the primary selection/evaluation metric; exact accuracy is secondary.",
        "CE remains competitive. Median decoding lowered test rank MAE to 0.149 from 0.167, but validation rank MAE was slightly worse (0.105 vs 0.102).",
        "Ordinal BCE respected the order but performed worse on this run (test rank MAE 0.279; exact accuracy 76.5%).",
        "One seed is not enough to claim a reliable win. Repeat across seeds; keep the test set held out until the final comparison.",
    ], 0.9, 1.55, 11.5, 4.7)
    add_text(slide, "Reproducibility: seed " + str(config.get("seed", 42)) + "  /  " + str(config.get("device", "unknown")) + "  /  checkpoint epoch " + str(summary.get("best_epoch", "?")), 0.9, 6.35, 11.5, 0.4, 14, MUTED, True)

    output = args.output or run_dir / "model_upgrade.pptx"
    output.parent.mkdir(parents=True, exist_ok=True)
    presentation.save(output)
    print(f"saved presentation to {output}")


if __name__ == "__main__":
    main()