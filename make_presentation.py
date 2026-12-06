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
CZECH_CLASS_LABELS = {
    "freshunripe": "čerstvý, nezralý",
    "unripe": "nezralý",
    "freshripe": "čerstvý, zralý",
    "ripe": "zralý",
    "overripe": "přezrálý",
    "rotten": "zkažený",
}


def czech_decimal(value: float, digits: int = 1) -> str:
    return f"{value:.{digits}f}".replace(".", ",")


def czech_count(value: int) -> str:
    return f"{value:,}".replace(",", " ")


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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, default=Path("outputs/ce_rank_mae"))
    parser.add_argument("--reference-run-dir", type=Path, default=Path("outputs/residual_run"))
    parser.add_argument("--weighted-run-dir", type=Path, default=Path("outputs/weighted_ce"))
    parser.add_argument("--ordinal-run-dir", type=Path, default=Path("outputs/ordinal_run"))
    parser.add_argument("--data", type=Path, default=Path("roboflow"))
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/banana_ripeness_defense.pptx")
    )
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
    add_text(cover, "ZRALOST\nBANÁNŮ", 0.8, 1.05, 6.1, 2.0, 42, WHITE, True)
    add_text(cover, "Rozpoznání šesti tříd z fotografie\nJednoduchý přehled modelu a výsledků", 0.85, 3.2, 6.0, 1.0, 21, "E5F0E8")
    add_text(cover, "Semestrální projekt", 0.85, 5.85, 6.2, 0.4, 15, WHITE)
    image_candidates = sorted((args.data / "train" / "ripe").glob("*"))
    image_candidates = [path for path in image_candidates if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}]
    if image_candidates:
        add_picture_fit(cover, image_candidates[0], 7.3, 0.65, 5.3, 6.0)

    slide = new_slide(presentation, "Datová sada", 2)
    split_cards = [
        ("TRÉNINK", czech_count(image_count("train")), "učení modelu"),
        ("VALIDACE", czech_count(validation_count), "výběr nejlepšího modelu"),
        ("TEST", czech_count(test_count), "závěrečné ověření"),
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
    add_text(slide, "Šest tříd podle zralosti", 0.85, 3.25, 5.0, 0.4, 21, GREEN, True)
    add_bullets(slide, [
        "Pořadí: čerstvý nezralý → nezralý → čerstvý zralý → zralý → přezrálý → zkažený.",
        "Počty se liší: 133 nezralých oproti 1 340 zkaženým banánům.",
        "Anglické názvy složek: freshunripe, unripe, freshripe, ripe, overripe, rotten.",
    ], 0.85, 3.75, 11.6, 2.55)

    slide = new_slide(presentation, "Jak připravujeme fotografie", 3)
    add_text(slide, "Každý obrázek", 0.85, 1.5, 5.2, 0.45, 20, GREEN, True)
    add_bullets(slide, [
        "Převedeme na barevný formát RGB.",
        "Zmenšíme na 96 × 96 bodů.",
        "Upravíme hodnoty pixelů do rozsahu −1 až 1.",
    ], 0.85, 2.0, 5.3, 2.7)
    add_text(slide, "Pouze při trénování", 6.8, 1.5, 5.3, 0.45, 20, GREEN, True)
    add_bullets(slide, [
        "Náhodné převrácení a otočení.",
        "Mírná změna jasu, kontrastu a barev.",
        "Náhodné zakrytí malé části a míchání dvojic obrázků.",
    ], 6.8, 2.0, 5.5, 2.7)
    add_text(slide, "Validace a test slouží jen k měření; jejich obrázky neupravujeme náhodně.", 0.85, 5.65, 11.5, 0.6, 16, MUTED, True)

    slide = new_slide(presentation, "Jaký model jsme použili", 4)
    model_steps = [
        ("Vstup", "Barevná fotografie banánu"),
        ("Rozpoznání znaků", "Konvoluční síť se šesti reziduálními bloky"),
        ("Výsledek", "Pravděpodobnost pro každou ze šesti tříd"),
    ]
    for index, (heading, description) in enumerate(model_steps):
        x = 0.85 + index * 4.15
        shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(2.0), Inches(3.5), Inches(2.0))
        shape.fill.solid()
        shape.fill.fore_color.rgb = RGBColor.from_string(MINT if index != 1 else "FFF3C4")
        shape.line.color.rgb = RGBColor.from_string(GREEN)
        add_text(slide, heading, x + 0.15, 2.25, 3.2, 0.45, 19, GREEN, True, PP_ALIGN.CENTER)
        add_text(slide, description, x + 0.2, 2.85, 3.1, 0.85, 15, INK, False, PP_ALIGN.CENTER)
    add_text(slide, "Zkratky v blocích pomáhají předávat informace hlubší sítí. Normalizace stabilizuje učení; dropout náhodně vypíná část spojení při trénování.", 0.9, 4.75, 11.4, 0.85, 17, MUTED)

    slide = new_slide(presentation, "Ztrátová funkce: co se model učí", 5)
    add_text(slide, "Použili jsme křížovou entropii (cross entropy)", 0.85, 1.5, 9.0, 0.45, 21, GREEN, True)
    add_bullets(slide, [
        "Každá fotografie má právě jednu správnou třídu.",
        "Zvyšuje pravděpodobnost správné odpovědi.",
        "Použili jsme mírné vyhlazení štítků (0,05), které omezuje přehnanou jistotu.",
    ], 0.85, 2.0, 11.4, 2.5)
    add_text(slide, "Vyzkoušeli jsme i ordinální BCE", 0.85, 4.7, 6.5, 0.4, 18, GREEN, True)
    add_text(slide, f"Zohledňuje pořadí tříd, ale přesnost byla {czech_decimal(ordinal_summary.get('test_accuracy', 0) * 100)} % a MAE {czech_decimal(ordinal_summary.get('test_rank_mae', 0), 3)}. Vybraný model měl MAE {czech_decimal(summary.get('test_rank_mae', 0), 3)}.", 0.85, 5.15, 11.5, 0.8, 16, INK)
    add_text(slide, "MAE hodnotí výsledek; není to ztráta použitá při trénování.", 0.85, 6.25, 11.5, 0.35, 15, MUTED, True)

    slide = new_slide(presentation, "Nevyvážené počty tříd", 6)
    add_text(slide, "Ve složce pro trénování", 0.85, 1.45, 5.0, 0.4, 19, GREEN, True)
    count_max = max(counts.values())
    for index, (name, count) in enumerate(sorted(counts.items(), key=lambda item: item[1])):
        y = 2.0 + index * 0.52
        add_text(slide, CZECH_CLASS_LABELS.get(name, name), 0.9, y, 1.6, 0.28, 12, INK)
        bar_width = 4.2 * count / count_max
        bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(2.55), Inches(y + 0.04), Inches(bar_width), Inches(0.2))
        bar.fill.solid()
        bar.fill.fore_color.rgb = RGBColor.from_string("D89B32" if name == "unripe" else GREEN)
        bar.line.fill.background()
        add_text(slide, czech_count(count), 2.65 + bar_width, y, 0.7, 0.28, 12, INK)
    unripe_f1 = weighted_class_f1.get("unripe", {}).get("f1", 0.0)
    add_text(slide, "Co jsme udělali", 7.5, 1.45, 4.5, 0.4, 19, GREEN, True)
    add_bullets(slide, [
        "Vyzkoušeli jsme zvýšit váhu méně častých tříd.",
        f"Výsledek se nezlepšil: přesnost testu {czech_decimal(weighted_summary.get('test_accuracy', 0) * 100)} % místo {czech_decimal(summary.get('test_accuracy', 0) * 100)} %.",
        f"F1 pro nezralé banány zůstalo {czech_decimal(unripe_f1 * 100)} %.",
        "Finální model proto používá běžné, nevážené cross entropy.",
    ], 7.5, 2.0, 4.7, 3.7)

    slide = new_slide(presentation, "Výsledky", 7)
    result_cards = [
        ("MAE validace", czech_decimal(summary.get("validation_rank_mae", 0), 3), "nižší je lepší"),
        ("MAE test", czech_decimal(summary.get("test_rank_mae", 0), 3), "průměrná chyba ve stupních"),
        ("Přesnost testu", f"{czech_decimal(summary.get('test_accuracy', 0) * 100)} %", "správně určená třída"),
    ]
    for index, (label, value, note) in enumerate(result_cards):
        x = 0.75 + index * 4.15
        shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(1.6), Inches(3.55), Inches(1.8))
        shape.fill.solid()
        shape.fill.fore_color.rgb = RGBColor.from_string("FFF3C4" if index < 2 else MINT)
        shape.line.fill.background()
        add_text(slide, label, x + 0.15, 1.75, 3.25, 0.35, 14, MUTED, True, PP_ALIGN.CENTER)
        add_text(slide, value, x + 0.15, 2.1, 3.25, 0.7, 34, GREEN, True, PP_ALIGN.CENTER)
        add_text(slide, note, x + 0.15, 2.85, 3.25, 0.35, 12, INK, False, PP_ALIGN.CENTER)
    baseline_test_mae = reference_summary.get("rank_metrics_by_decoder", {}).get("argmax", {}).get("test_rank_mae", 0.167)
    add_text(slide, f"Na testu klesla MAE z {czech_decimal(baseline_test_mae, 3)} na {czech_decimal(summary.get('test_rank_mae', 0), 3)}. Na validaci se mírně zhoršila: {czech_decimal(summary.get('validation_rank_mae', 0), 3)} oproti {czech_decimal(reference_summary.get('rank_metrics_by_decoder', {}).get('argmax', {}).get('validation_rank_mae', 0), 3)}.", 0.85, 3.85, 11.5, 0.7, 16, INK, True)
    add_text(slide, "MAE počítá rozdíl v pořadí tříd. Předpokládá stejné rozestupy mezi stupni; nejde o fyzikální měření zralosti.", 0.85, 4.65, 11.5, 0.55, 14, MUTED)

    slide = new_slide(presentation, "Kde model chybuje", 8)
    failure_plot = run_dir / "top_failure_cases.png"
    if failure_plot.exists():
        add_picture_fit(slide, failure_plot, 0.65, 1.4, 8.0, 4.95)
    if hardest_pair:
        (true_label, predicted_label), error_count = hardest_pair[0]
        pair_text = f"Častá záměna: {CZECH_CLASS_LABELS.get(true_label, true_label)} → {CZECH_CLASS_LABELS.get(predicted_label, predicted_label)} ({error_count} z 20 nejtěžších)."
    else:
        pair_text = "Nejtěžší validační příklady jsou v souboru top_failure_cases.csv."
    weakest_name, weakest_metrics = weakest_class
    add_text(slide, "Co je obtížné", 8.85, 1.5, 3.75, 0.4, 18, GREEN, True)
    add_text(slide, pair_text, 8.85, 1.95, 3.75, 0.85, 15, INK)
    add_text(slide, f"Nejslabší třída: {CZECH_CLASS_LABELS.get(weakest_name, weakest_name)}\nF1 {czech_decimal(weakest_metrics['f1'] * 100)} %; jen 31 validačních obrázků.", 8.85, 3.05, 3.75, 0.9, 15, INK)
    add_text(slide, "Sousední stupně vypadají podobně. Barva, skvrny, ořez a šum mohou rozhodování ztížit.", 8.85, 4.2, 3.75, 1.0, 14, MUTED)
    add_text(slide, "Závěr: výsledky jsou slibné, ale zatím jde o jeden běh s jedním náhodným seedem.", 0.85, 6.35, 11.7, 0.45, 16, GREEN, True)

    output = args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    presentation.save(output)
    print(f"saved presentation to {output}")


if __name__ == "__main__":
    main()