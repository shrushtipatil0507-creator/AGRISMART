"""Build a downloadable PDF summary of the results from one AgriSmart session.

The app collects results in a dictionary as the user works through the tabs:

    {
        "crop":        {"inputs": {...}, "prediction": "rice", "top_k": [...]},
        "disease":     {"predicted_class": ..., "confidence": ..., "is_uncertain": ...,
                        "image": PIL.Image, "heatmap": PIL.Image or None},
        "weather":     {"place": {...}, "weather": {...}, "risks": [...]},
        "fertilizer":  output of advisory_rules.fertilizer_advisory,
        "irrigation":  output of advisory_rules.irrigation_advisory,
    }

Every section is optional; sections that were not run are listed at the end.

Layout: a header band with the title and date, an "At a glance" summary of the
key results, one numbered section per module, and a closing notes box.
"""
from __future__ import annotations

from datetime import date, datetime
from typing import Any

from fpdf import FPDF
from fpdf.enums import TableBordersLayout, TableCellFillMode, XPos, YPos
from fpdf.fonts import FontFace

SECTION_TITLES = {
    "crop": "Crop recommendation",
    "disease": "Plant health (tomato leaf)",
    "weather": "Weather and risk screening",
    "fertilizer": "Fertilizer advisory",
    "irrigation": "Irrigation advisory",
}

# Colours (RGB)
GREEN = (34, 102, 51)
GREEN_LIGHT = (232, 243, 234)
INK = (33, 37, 41)
MUTED = (108, 117, 125)
RULE = (206, 212, 218)
ZEBRA = (246, 248, 247)
AMBER = (191, 118, 0)
AMBER_LIGHT = (255, 244, 222)
BLUE = (30, 96, 160)
BLUE_LIGHT = (229, 239, 250)
GREY_LIGHT = (241, 243, 245)

INPUT_LABELS = {
    "N": ("Nitrogen (N)", "dataset units"),
    "P": ("Phosphorus (P)", "dataset units"),
    "K": ("Potassium (K)", "dataset units"),
    "temperature": ("Temperature", "\u00b0C"),
    "humidity": ("Relative humidity", "%"),
    "ph": ("Soil pH", ""),
    "rainfall": ("Rainfall", "dataset units"),
}

# The built-in PDF fonts only cover Latin-1, so replace the few other
# characters the app uses.
_REPLACEMENTS = {
    "\u2014": "-", "\u2013": "-", "\u2018": "'", "\u2019": "'",
    "\u201c": '"', "\u201d": '"', "\u2026": "...", "\u2192": "->", "\u2265": ">=",
}


def _clean(text: Any) -> str:
    text = str(text)
    for old, new in _REPLACEMENTS.items():
        text = text.replace(old, new)
    return text.encode("latin-1", errors="replace").decode("latin-1")


def _pretty(name: str) -> str:
    return " ".join(name.replace("_", " ").split())


def _number(value: Any, digits: int = 1) -> str:
    if isinstance(value, (int, float)):
        return f"{value:.{digits}f}"
    return "-"


def _short_date(text: str) -> str:
    try:
        return date.fromisoformat(text).strftime("%a %d %b")
    except (TypeError, ValueError):
        return _clean(text)


class _ReportPDF(FPDF):
    generated_at: datetime

    def header(self):
        if self.page_no() == 1:
            self.set_fill_color(*GREEN)
            self.rect(0, 0, self.w, 30, style="F")
            self.set_xy(self.l_margin, 8)
            self.set_text_color(255, 255, 255)
            self.set_font("Helvetica", "B", 20)
            self.cell(100, 9, "AgriSmart")
            self.set_font("Helvetica", "", 9)
            self.set_xy(self.w - self.r_margin - 80, 9)
            self.cell(80, 5, "SESSION REPORT", align="R")
            self.set_xy(self.l_margin, 18)
            self.set_font("Helvetica", "", 10)
            self.cell(100, 5, "Explainable crop advisory & plant health monitoring")
            self.set_xy(self.w - self.r_margin - 80, 15)
            self.cell(80, 5, f"{self.generated_at:%d %B %Y, %H:%M}", align="R")
            self.set_y(38)
        else:
            self.set_y(8)
            self.set_font("Helvetica", "B", 9)
            self.set_text_color(*GREEN)
            self.cell(0, 5, "AgriSmart", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
            self.set_draw_color(*RULE)
            self.set_line_width(0.3)
            self.line(self.l_margin, 14.5, self.w - self.r_margin, 14.5)
            self.set_y(20)
        self.set_text_color(*INK)

    def footer(self):
        self.set_y(-13)
        self.set_draw_color(*RULE)
        self.set_line_width(0.3)
        self.line(self.l_margin, self.get_y(), self.w - self.r_margin, self.get_y())
        self.ln(2)
        self.set_font("Helvetica", "", 7.5)
        self.set_text_color(*MUTED)
        self.cell(0, 4, "AgriSmart - academic decision-support prototype. Not a substitute for expert agronomic advice.")
        self.set_x(self.l_margin)
        self.cell(0, 4, f"Page {self.page_no()} of {{nb}}", align="R")


# ---------------------------------------------------------------- helpers

def _content_width(pdf: FPDF) -> float:
    return pdf.w - pdf.l_margin - pdf.r_margin


def _ensure_space(pdf: FPDF, height: float) -> None:
    if pdf.get_y() + height > pdf.h - pdf.b_margin:
        pdf.add_page()


def _section_heading(pdf: FPDF, number: int, title: str) -> None:
    _ensure_space(pdf, 45)
    pdf.ln(4)
    y = pdf.get_y()
    pdf.set_fill_color(*GREEN)
    pdf.rect(pdf.l_margin, y + 0.8, 7, 7, style="F")
    pdf.set_xy(pdf.l_margin, y + 0.8)
    pdf.set_font("Helvetica", "B", 10)
    pdf.set_text_color(255, 255, 255)
    pdf.cell(7, 7, str(number), align="C")
    pdf.set_xy(pdf.l_margin + 10, y)
    pdf.set_font("Helvetica", "B", 13)
    pdf.set_text_color(*GREEN)
    pdf.cell(0, 8.5, _clean(title))
    pdf.set_draw_color(*RULE)
    pdf.set_line_width(0.3)
    pdf.line(pdf.l_margin, y + 10.5, pdf.w - pdf.r_margin, y + 10.5)
    pdf.set_xy(pdf.l_margin, y + 13)
    pdf.set_text_color(*INK)


def _sub_heading(pdf: FPDF, text: str) -> None:
    pdf.set_font("Helvetica", "B", 9)
    pdf.set_text_color(*MUTED)
    pdf.cell(0, 6, _clean(text.upper()), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_text_color(*INK)


def _paragraph(pdf: FPDF, text: str, size: float = 9.5, color=INK, style: str = "") -> None:
    pdf.set_font("Helvetica", style, size)
    lines = pdf.multi_cell(0, size * 0.5, _clean(text), dry_run=True, output="LINES")
    _ensure_space(pdf, len(lines) * size * 0.5 + 1)
    pdf.set_text_color(*color)
    pdf.multi_cell(0, size * 0.5, _clean(text), align="L", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_text_color(*INK)


def _note(pdf: FPDF, text: str) -> None:
    pdf.ln(1)
    _paragraph(pdf, text, size=8, color=MUTED, style="I")


def _callout(pdf: FPDF, text: str, accent, background, label: str | None = None) -> None:
    """A tinted box with a coloured bar on the left."""
    width = _content_width(pdf)
    pdf.set_font("Helvetica", "", 9)
    body = _clean(text if not label else f"{label}  {text}")
    lines = pdf.multi_cell(width - 9, 4.6, body, dry_run=True, output="LINES")
    height = len(lines) * 4.6 + 5
    _ensure_space(pdf, height + 2)
    x, y = pdf.l_margin, pdf.get_y()
    pdf.set_fill_color(*background)
    pdf.rect(x, y, width, height, style="F")
    pdf.set_fill_color(*accent)
    pdf.rect(x, y, 1.6, height, style="F")
    pdf.set_xy(x + 5, y + 2.5)
    if label:
        pdf.set_font("Helvetica", "B", 9)
        pdf.set_text_color(*accent)
        label_width = pdf.get_string_width(_clean(label)) + 2
        pdf.cell(label_width, 4.6, _clean(label))
        pdf.set_text_color(*INK)
        pdf.set_font("Helvetica", "", 9)
        pdf.multi_cell(width - 9 - label_width, 4.6, _clean(text), align="L",
                       new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    else:
        pdf.set_text_color(*INK)
        pdf.multi_cell(width - 9, 4.6, body, align="L", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_y(y + height + 2)


def _pill(pdf: FPDF, text: str, color, background) -> None:
    pdf.set_font("Helvetica", "B", 8.5)
    text = _clean(text.upper())
    width = pdf.get_string_width(text) + 6
    x, y = pdf.get_x(), pdf.get_y()
    pdf.set_fill_color(*background)
    pdf.rect(x, y, width, 6, style="F", round_corners=True, corner_radius=1.5)
    pdf.set_text_color(*color)
    pdf.cell(width, 6, text, align="C")
    pdf.set_text_color(*INK)


def _table(pdf: FPDF, rows: list[list[str]], col_widths, align=None, width=None) -> None:
    """Simple table: bold shaded heading row, zebra rows, horizontal rules."""
    pdf.set_font("Helvetica", "", 9)
    pdf.set_draw_color(*RULE)
    pdf.set_line_width(0.2)
    pdf.set_fill_color(255, 255, 255)
    with pdf.table(
        col_widths=col_widths,
        width=width or _content_width(pdf),
        align="LEFT",
        text_align=align or "LEFT",
        borders_layout=TableBordersLayout.HORIZONTAL_LINES,
        cell_fill_color=ZEBRA,
        cell_fill_mode=TableCellFillMode.EVEN_ROWS,
        headings_style=FontFace(emphasis="BOLD", color=GREEN, fill_color=GREEN_LIGHT, size_pt=8.5),
        line_height=5,
        padding=(1.4, 2),
    ) as table:
        for row in rows:
            table_row = table.row()
            for value in row:
                table_row.cell(_clean(value))
    pdf.ln(2)


# ---------------------------------------------------------------- summary

def _summary_cards(results: dict) -> list[tuple[str, str, str]]:
    cards = []
    crop = results.get("crop")
    if crop:
        top = (crop.get("top_k") or [{}])[0]
        detail = f"{top['score'] * 100:.1f}% of trees agree" if "score" in top else ""
        cards.append(("Recommended crop", _pretty(crop.get("prediction", "-")).title(), detail))
    disease = results.get("disease")
    if disease:
        status = "Low confidence" if disease.get("is_uncertain") else _pretty(disease.get("predicted_class", "-"))
        cards.append(("Leaf check", status, f"Model score {disease.get('confidence', 0) * 100:.1f}%"))
    weather = results.get("weather")
    if weather:
        watch = sum(1 for risk in weather.get("risks", []) if risk.get("level") == "Watch")
        cards.append((
            "Weather",
            weather.get("place", {}).get("name", "-"),
            f"{watch} watch flag{'s' if watch != 1 else ''}" if watch else "No watch flags",
        ))
    irrigation = results.get("irrigation")
    if irrigation:
        first_sentence = irrigation.get("recommendation", "-").split(".")[0]
        cards.append(("Irrigation", first_sentence, f"{irrigation.get('forecast_rain_mm', 0):g} mm rain expected"))
    fertilizer = results.get("fertilizer")
    if fertilizer and len(cards) < 4:
        low = [item["nutrient"].split(" ")[0] for item in fertilizer.get("items", []) if item["status"] == "Low"]
        cards.append(("Soil nutrients", ", ".join(low) + " low" if low else "No low ratings", fertilizer.get("crop", "")))
    return cards[:4]


def _draw_summary(pdf: FPDF, results: dict) -> None:
    cards = _summary_cards(results)
    if not cards:
        return
    pdf.set_font("Helvetica", "B", 11)
    pdf.set_text_color(*INK)
    pdf.cell(0, 7, "At a glance", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    gap = 3
    width = (_content_width(pdf) - gap * (len(cards) - 1)) / len(cards)
    height = 24
    top = pdf.get_y() + 1
    for index, (label, value, detail) in enumerate(cards):
        x = pdf.l_margin + index * (width + gap)
        pdf.set_fill_color(*GREY_LIGHT)
        pdf.rect(x, top, width, height, style="F", round_corners=True, corner_radius=2)
        pdf.set_fill_color(*GREEN)
        pdf.rect(x, top, width, 1.2, style="F")
        pdf.set_xy(x + 3, top + 3.5)
        pdf.set_font("Helvetica", "", 7.5)
        pdf.set_text_color(*MUTED)
        pdf.cell(width - 6, 4, _clean(label.upper()))
        pdf.set_xy(x + 3, top + 8.5)
        pdf.set_font("Helvetica", "B", 10.5 if len(value) < 22 else 9)
        pdf.set_text_color(*INK)
        pdf.multi_cell(width - 6, 4.6, _clean(value), align="L", max_line_height=4.6)
        pdf.set_xy(x + 3, top + height - 6)
        pdf.set_font("Helvetica", "", 7.5)
        pdf.set_text_color(*MUTED)
        pdf.cell(width - 6, 4, _clean(detail))
    pdf.set_text_color(*INK)
    pdf.set_y(top + height + 3)


# ---------------------------------------------------------------- sections

def _crop_section(pdf: FPDF, crop: dict) -> None:
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(pdf.get_string_width("Recommended crop: "), 7, "Recommended crop: ")
    pdf.set_font("Helvetica", "B", 12)
    pdf.set_text_color(*GREEN)
    pdf.cell(0, 7, _clean(_pretty(crop.get("prediction", "-")).title()), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_text_color(*INK)
    pdf.ln(2)

    gap = 8
    left_width = (_content_width(pdf) - gap) * 0.52
    right_x = pdf.l_margin + left_width + gap
    right_width = _content_width(pdf) - left_width - gap
    top = pdf.get_y()

    _sub_heading(pdf, "Inputs")
    rows = [["Parameter", "Value", "Unit"]]
    for key, value in crop.get("inputs", {}).items():
        label, unit = INPUT_LABELS.get(key, (key, ""))
        rows.append([label, f"{value:g}" if isinstance(value, (int, float)) else "-", unit])
    _table(pdf, rows, col_widths=(45, 22, 33), width=left_width)
    left_bottom = pdf.get_y()

    pdf.set_xy(right_x, top)
    pdf.set_font("Helvetica", "B", 9)
    pdf.set_text_color(*MUTED)
    pdf.cell(right_width, 6, "TOP MATCHES", new_x=XPos.LEFT, new_y=YPos.NEXT)
    label_width, bar_area = 28, right_width - 28 - 14
    for item in crop.get("top_k", []):
        y = pdf.get_y() + 1.5
        pdf.set_xy(right_x, y)
        pdf.set_font("Helvetica", "", 9.5)
        pdf.set_text_color(*INK)
        pdf.cell(label_width, 6, _clean(_pretty(item["crop"]).title()))
        pdf.set_fill_color(*GREY_LIGHT)
        pdf.rect(right_x + label_width, y + 1, bar_area, 4, style="F")
        pdf.set_fill_color(*GREEN)
        pdf.rect(right_x + label_width, y + 1, max(bar_area * item["score"], 0.6), 4, style="F")
        pdf.set_xy(right_x + label_width + bar_area + 1, y)
        pdf.set_font("Helvetica", "B", 9)
        pdf.cell(13, 6, f"{item['score'] * 100:.1f}%", align="R")
        pdf.set_y(y + 6)
    pdf.set_x(right_x)
    pdf.set_font("Helvetica", "I", 7.5)
    pdf.set_text_color(*MUTED)
    pdf.multi_cell(right_width, 3.8, "Share of the Random Forest's trees voting for each crop. "
                   "Not a probability of success in the field.", align="L")
    pdf.set_text_color(*INK)
    pdf.set_y(max(left_bottom, pdf.get_y()) + 1)


def _disease_section(pdf: FPDF, disease: dict) -> None:
    name = _pretty(disease.get("predicted_class", "-"))
    confidence = disease.get("confidence", 0) * 100
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(pdf.get_string_width("Predicted category: "), 7, "Predicted category: ")
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(pdf.get_string_width(_clean(name)) + 4, 7, _clean(name))
    pdf.set_xy(pdf.get_x(), pdf.get_y() + 0.5)
    if disease.get("is_uncertain"):
        _pill(pdf, "Low confidence", MUTED, GREY_LIGHT)
    elif name.lower().endswith("healthy"):
        _pill(pdf, "Healthy", GREEN, GREEN_LIGHT)
    else:
        _pill(pdf, "Disease detected", AMBER, AMBER_LIGHT)
    pdf.ln(7)
    _paragraph(pdf, f"Model score: {confidence:.2f}%  (abstention threshold: 60%)", size=9.5)

    images = [(disease.get("image"), "Uploaded leaf"),
              (disease.get("heatmap"), "Grad-CAM: red = most influence on the prediction")]
    images = [(img, label) for img, label in images if img is not None]
    if images:
        size = 56
        _ensure_space(pdf, size + 12)
        pdf.ln(2)
        top = pdf.get_y()
        for position, (img, label) in enumerate(images):
            x = pdf.l_margin + position * (size + 12)
            pdf.image(img.convert("RGB").resize((500, 500)), x=x, y=top, w=size, h=size)
            pdf.set_draw_color(*RULE)
            pdf.set_line_width(0.3)
            pdf.rect(x, top, size, size)
            pdf.set_xy(x, top + size + 1.5)
            pdf.set_font("Helvetica", "I", 7.5)
            pdf.set_text_color(*MUTED)
            pdf.cell(size, 4, _clean(label), align="C")
        pdf.set_text_color(*INK)
        pdf.set_y(top + size + 7)
    if disease.get("is_uncertain"):
        _callout(pdf, "The score is below the 60% threshold. Retake the photo in good light with one leaf filling the frame.",
                 MUTED, GREY_LIGHT)
    _note(pdf, "The model covers 10 tomato PlantVillage categories only. Field photos, other crops and unlisted "
               "diseases may be misclassified. The heatmap shows where the model looked, not where the disease is. "
               "Confirm treatment decisions with an agricultural expert.")


def _weather_section(pdf: FPDF, weather: dict) -> None:
    place = weather.get("place", {})
    data = weather.get("weather", {})
    current, daily = data.get("current", {}), data.get("daily", {})
    location = ", ".join(part for part in (place.get("name"), place.get("admin1"), place.get("country")) if part)
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 7, _clean(location or "-"), new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    stats = [
        ("Temperature", f"{_number(current.get('temperature_2m'))} \u00b0C"),
        ("Humidity", f"{_number(current.get('relative_humidity_2m'), 0)}%"),
        ("Precipitation now", f"{_number(current.get('precipitation'))} mm"),
    ]
    gap, width = 3, (_content_width(pdf) - 6) / 3
    top = pdf.get_y() + 1
    for index, (label, value) in enumerate(stats):
        x = pdf.l_margin + index * (width + gap)
        pdf.set_fill_color(*GREY_LIGHT)
        pdf.rect(x, top, width, 13, style="F", round_corners=True, corner_radius=1.5)
        pdf.set_xy(x + 3, top + 1.8)
        pdf.set_font("Helvetica", "", 7.5)
        pdf.set_text_color(*MUTED)
        pdf.cell(width - 6, 4, label.upper())
        pdf.set_xy(x + 3, top + 6)
        pdf.set_font("Helvetica", "B", 11)
        pdf.set_text_color(*INK)
        pdf.cell(width - 6, 5.5, _clean(value))
    pdf.set_y(top + 17)

    dates = daily.get("time", [])
    if dates:
        _sub_heading(pdf, "Five-day forecast")
        rows = [["Date", "Min \u00b0C", "Max \u00b0C", "Rain (mm)", "Rain chance"]]
        def column(name):
            values = daily.get(name) or []
            return values + [None] * (len(dates) - len(values))
        for day, low, high, rain, chance in zip(dates, column("temperature_2m_min"), column("temperature_2m_max"),
                                                column("precipitation_sum"), column("precipitation_probability_max")):
            rows.append([_short_date(day), _number(low), _number(high), _number(rain),
                         "-" if chance is None else f"{_number(chance, 0)}%"])
        _table(pdf, rows, col_widths=(36, 24, 24, 24, 24), align=("LEFT", "RIGHT", "RIGHT", "RIGHT", "RIGHT"))

    risks = weather.get("risks", [])
    if risks:
        _sub_heading(pdf, "Screening flags")
        for risk in risks:
            if risk.get("level") == "Watch":
                _callout(pdf, f"{risk['title']}. {risk['detail']}", AMBER, AMBER_LIGHT, label="WATCH")
            else:
                _callout(pdf, f"{risk['title']}. {risk['detail']}", BLUE, BLUE_LIGHT, label="INFO")
    _note(pdf, "Forecast data: Open-Meteo. Thresholds are illustrative prototype rules, not locally calibrated.")


def _fertilizer_section(pdf: FPDF, advice: dict) -> None:
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(0, 7, _clean(f"Crop: {advice.get('crop', '-')}"), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    rows = [["Nutrient", "Soil-test status", "Guidance"]]
    for item in advice.get("items", []):
        rows.append([item["nutrient"], item["status"], item["guidance"]])
    _table(pdf, rows, col_widths=(30, 26, 124))
    _callout(pdf, advice.get("principle", ""), GREEN, GREEN_LIGHT)
    _note(pdf, advice.get("source", ""))


def _irrigation_section(pdf: FPDF, advice: dict) -> None:
    _callout(pdf, advice.get("recommendation", ""), GREEN, GREEN_LIGHT, label="RECOMMENDATION")
    rows = [
        ["Detail", "Value"],
        ["Crop", advice.get("crop", "-")],
        ["Crop stage", advice.get("stage", "-")],
        ["Expected rainfall (24-48 h)", f"{advice.get('forecast_rain_mm', 0):g} mm"],
        ["Reason", advice.get("reason", "-")],
    ]
    _table(pdf, rows, col_widths=(50, 130))
    _note(pdf, advice.get("limitation", ""))


_SECTION_WRITERS = {
    "crop": _crop_section,
    "disease": _disease_section,
    "weather": _weather_section,
    "fertilizer": _fertilizer_section,
    "irrigation": _irrigation_section,
}


# ---------------------------------------------------------------- main entry

def build_report_pdf(results: dict, generated_at: datetime | None = None) -> bytes:
    """Return the PDF report as bytes, ready for st.download_button."""
    pdf = _ReportPDF(format="A4")
    pdf.generated_at = generated_at or datetime.now()
    pdf.set_title("AgriSmart session report")
    pdf.set_author("AgriSmart")
    pdf.set_margins(15, 15, 15)
    pdf.set_auto_page_break(auto=True, margin=18)
    pdf.alias_nb_pages()
    pdf.add_page()

    _draw_summary(pdf, results)

    number = 0
    not_run = []
    for key, title in SECTION_TITLES.items():
        section = results.get(key)
        if not section:
            not_run.append(title)
            continue
        number += 1
        _section_heading(pdf, number, title)
        _SECTION_WRITERS[key](pdf, section)

    if not number:
        _callout(pdf, "No modules were run in this session. Use the dashboard tabs, then download the report again.",
                 MUTED, GREY_LIGHT)
    elif not_run:
        pdf.ln(3)
        _paragraph(pdf, "Not run in this session: " + ", ".join(not_run) + ".", size=8.5, color=MUTED)

    pdf.ln(3)
    _ensure_space(pdf, 30)
    _sub_heading(pdf, "Important")
    _paragraph(pdf, (
        "AgriSmart is an academic decision-support prototype. Model outputs come from the crop recommendation "
        "dataset and PlantVillage benchmark images and may not reflect real field conditions. It does not replace "
        "a laboratory soil test, local KVK or Department of Agriculture recommendations, plant pathology "
        "diagnosis or field inspection."
    ), size=8, color=MUTED)

    return bytes(pdf.output())
