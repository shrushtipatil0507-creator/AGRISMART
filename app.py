from datetime import datetime
from pathlib import Path
import json

import pandas as pd
import streamlit as st
import joblib
import matplotlib.pyplot as plt
from matplotlib import font_manager
from PIL import Image

from src.predict_disease import predict_disease
from src.predict_crop import predict_crop_top_k
from src.gradcam import compute_gradcam, overlay_heatmap
from src.weather_service import (
    WeatherServiceError,
    geocode_location,
    get_weather_forecast,
    build_weather_risks,
    forecast_rain_next_two_days,
)
from src.advisory_rules import fertilizer_advisory, irrigation_advisory
from src.report import build_report_pdf, SECTION_TITLES

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "crop_recommendation_model.joblib"
FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]

# Palette (also set in .streamlit/config.toml)
LEAF = "#24532F"     # main green
SPROUT = "#7E9F45"   # secondary green: bars, progress
SOIL = "#2F2A1E"     # text
MUTED = "#6F6650"

# Use the dashboard's body font in matplotlib charts too, when it is available.
_chart_font = ROOT / "static" / "fonts" / "Mukta-Regular.ttf"
if _chart_font.exists():
    font_manager.fontManager.addfont(str(_chart_font))
    plt.rcParams["font.family"] = "Mukta"

st.set_page_config(
    page_title="AgriSmart | Crop, leaf and weather advice",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Colours and fonts come from .streamlit/config.toml. This CSS adds the
# masthead, the notebook-style tabs and a few result styles.
st.html("""
<style>
.block-container { padding-top: 3.6rem; max-width: 1240px; }

/* Masthead: title over a band of crop rows receding into the distance */
.agri-mast {
    position: relative; overflow: hidden; background: #24532F; color: #FAF5E8;
    border-radius: 0.9rem; padding: 1.7rem 2.1rem 6.4rem;
}
.agri-mast h1 {
    font-family: "Zilla Slab", serif; font-weight: 700; font-size: 3.1rem; line-height: 1;
    letter-spacing: -0.01em; color: #FAF5E8; margin: 0; padding: 0;
}
.agri-mast p { color: #D9E4C6; font-size: 1.12rem; margin: 0.55rem 0 0; max-width: 34rem; }
.agri-field {
    position: absolute; left: -15%; right: -15%; bottom: 0; height: 7.5rem;
    perspective: 14rem; perspective-origin: 50% -40%; pointer-events: none;
}
.agri-rows {
    position: absolute; inset: 0; transform-origin: 50% 100%; transform: rotateX(64deg);
    background: repeating-linear-gradient(90deg, #7E9F45 0 0.55rem, #2C6438 0.55rem 2.1rem);
    -webkit-mask-image: linear-gradient(to top, #000 30%, transparent 92%);
            mask-image: linear-gradient(to top, #000 30%, transparent 92%);
}

/* Tabs as index tabs on a paper notebook sheet */
.stTabs [role="tablist"] { gap: 0.3rem; border-bottom: none; margin-top: 1.1rem; }
.stTabs [data-testid="stTab"] {
    background: #DCCBA3; border: 1px solid #CDB98A; border-bottom: none;
    border-radius: 0.55rem 0.55rem 0 0; padding: 0.5rem 1.2rem 0.45rem; margin-bottom: -1px;
}
.stTabs [data-testid="stTab"] p { font-weight: 500; color: #4A4433; }
.stTabs [data-testid="stTab"]:hover { background: #E5D6B2; }
.stTabs [data-testid="stTab"][aria-selected="true"] {
    background: #FAF5E8; box-shadow: inset 0 3px 0 #24532F; position: relative; z-index: 1;
}
.stTabs [data-testid="stTab"][aria-selected="true"] p { color: #24532F; font-weight: 600; }
.stTabs .react-aria-SelectionIndicator { display: none; }
.stTabs [role="tabpanel"] {
    background: #FAF5E8; border: 1px solid #CDB98A; border-radius: 0 0.8rem 0.8rem 0.8rem;
    padding: 1.5rem 1.9rem 1.9rem;
}
.stTabs [data-testid="stTab"]:focus-visible { outline: 2px solid #24532F; outline-offset: 2px; }

.agri-intro { color: #5C5543; font-size: 1.02rem; margin: -0.4rem 0 1.1rem; max-width: 46rem; }

/* Overview: what each tab does, as a ledger */
.stMarkdown table.agri-ledger { width: 100%; border-collapse: collapse; border: none; margin: 0; }
.stMarkdown table.agri-ledger th, .stMarkdown table.agri-ledger td {
    border-left: none; border-right: none; border-top: none; background: transparent;
}
.stMarkdown table.agri-ledger th {
    text-align: left; font-weight: 600; color: #6F6650; font-size: 0.92rem;
    border-bottom: 2px solid #24532F; padding: 0.4rem 0.8rem 0.4rem 0;
}
.stMarkdown table.agri-ledger td {
    border-bottom: 1px solid #DCCBA3; padding: 0.7rem 0.8rem 0.7rem 0;
    vertical-align: top; line-height: 1.45;
}
.stMarkdown table.agri-ledger td:first-child {
    font-family: "Zilla Slab", serif; font-weight: 700; font-size: 1.15rem; color: #24532F;
    white-space: nowrap;
}
.stMarkdown table.agri-ledger td:last-child { color: #6F6650; font-size: 0.95rem; }
.agri-record { border-left: 3px solid #7E9F45; padding: 0.2rem 0 0.2rem 1.1rem; margin-bottom: 1.4rem; }
.agri-record .fig {
    font-family: "Zilla Slab", serif; font-weight: 700; font-size: 2.6rem; line-height: 1; color: #24532F;
}
.agri-record .what { margin-top: 0.25rem; }
.agri-record .how { color: #6F6650; font-size: 0.92rem; }

/* Results */
.agri-result {
    background: #E3EAD3; border-left: 5px solid #7E9F45; border-radius: 0.5rem;
    padding: 0.85rem 1.2rem 0.9rem; margin-bottom: 0.9rem;
}
.agri-result .label { color: #4F6A41; font-size: 0.95rem; }
.agri-result .value {
    font-family: "Zilla Slab", serif; font-weight: 700; font-size: 2.3rem; line-height: 1.1; color: #24532F;
}
.agri-placeholder {
    border: 1.5px dashed #CDB98A; border-radius: 0.6rem; padding: 2.4rem 1.4rem;
    text-align: center; color: #7A7158; font-size: 1rem;
}
[data-testid="stMetricValue"] { font-family: "Zilla Slab", serif; font-weight: 700; color: #24532F; }
.agri-footer { color: #6F6650; font-size: 0.88rem; padding: 1.2rem 0 1.5rem; }

@media (max-width: 700px) {
    .agri-mast { padding: 1.3rem 1.3rem 4.6rem; }
    .agri-mast h1 { font-size: 2.3rem; }
    .stTabs [role="tabpanel"] { padding: 1.1rem 1rem 1.3rem; }
    .stMarkdown table.agri-ledger td:last-child, .stMarkdown table.agri-ledger th:last-child { display: none; }
}
</style>
""")


@st.cache_resource
def load_crop_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Crop model not found: {MODEL_PATH}")
    return joblib.load(MODEL_PATH)


@st.cache_data(ttl=1800, show_spinner=False)
def cached_geocode(location: str):
    return geocode_location(location)


@st.cache_data(ttl=1800, show_spinner=False)
def cached_weather(latitude: float, longitude: float, timezone: str):
    return get_weather_forecast(latitude, longitude, timezone)


def pretty(name: str) -> str:
    return " ".join(name.replace("_", " ").split())


def intro(text: str) -> None:
    st.markdown(f'<p class="agri-intro">{text}</p>', unsafe_allow_html=True)


def result_banner(label: str, value: str) -> None:
    st.markdown(
        f'<div class="agri-result"><div class="label">{label}</div>'
        f'<div class="value">{value}</div></div>',
        unsafe_allow_html=True,
    )


def placeholder(text: str) -> None:
    st.markdown(f'<div class="agri-placeholder">{text}</div>', unsafe_allow_html=True)


def transparent(fig) -> None:
    """Let matplotlib figures sit on the paper background."""
    fig.patch.set_alpha(0)
    for ax in fig.axes:
        ax.set_facecolor("none")


# Results from each tab are kept here so the Report tab can put them in one PDF.
report_results = st.session_state.setdefault("report_results", {})
# Value of the irrigation rainfall field; the Weather tab fills it in.
st.session_state.setdefault("irrigation_rain", 0.0)

st.markdown(
    """
    <header class="agri-mast">
      <h1>AgriSmart</h1>
      <p>Crop, leaf and weather advice for your field, with the reasoning shown.</p>
      <div class="agri-field" aria-hidden="true"><div class="agri-rows"></div></div>
    </header>
    """,
    unsafe_allow_html=True,
)

tabs = st.tabs([
    "Overview",
    "Crop",
    "Plant health",
    "Weather",
    "Fertilizer",
    "Irrigation",
    "Report",
])

# ------------------------------------------------------------------ Overview
with tabs[0]:
    guide_col, record_col = st.columns([1.75, 1], gap="large")
    with guide_col:
        st.subheader("What each tab tells you")
        st.markdown(
            """
            <table class="agri-ledger">
              <thead><tr><th>Tab</th><th>What you get</th><th>What you need</th></tr></thead>
              <tbody>
                <tr><td>Crop</td><td>The crops that best suit your soil and climate, and which values drove the choice.</td>
                    <td>Soil N, P, K and pH; temperature, humidity and rainfall</td></tr>
                <tr><td>Plant health</td><td>Whether a tomato leaf looks healthy or shows one of nine common problems, and where the model looked.</td>
                    <td>A clear photo of one tomato leaf</td></tr>
                <tr><td>Weather</td><td>Today's conditions, the next five days and simple risk flags.</td>
                    <td>Your town or city</td></tr>
                <tr><td>Fertilizer</td><td>Next steps for each nutrient, without guessing a dose.</td>
                    <td>Ratings from your soil health card</td></tr>
                <tr><td>Irrigation</td><td>Whether to water now or wait for rain.</td>
                    <td>Crop stage and how moist the soil feels</td></tr>
                <tr><td>Report</td><td>Everything you ran, in one PDF to keep or share.</td>
                    <td>At least one tab used</td></tr>
              </tbody>
            </table>
            """,
            unsafe_allow_html=True,
        )
    with record_col:
        st.subheader("How accurate the models are")
        st.markdown(
            """
            <div class="agri-record">
              <div class="fig">99.55%</div>
              <div class="what">of held-out test samples got the right crop</div>
              <div class="how">Random Forest, 200 trees, 22 crops</div>
            </div>
            <div class="agri-record">
              <div class="fig">94.59%</div>
              <div class="what">of held-out leaf images got the right category</div>
              <div class="how">MobileNetV2, 10 tomato categories</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption(
            "Figures come from the project's saved evaluation reports. Accuracy on benchmark data "
            "does not guarantee the same results in your field."
        )
        st.info("New here? Open the **Crop** tab: its default values are a worked example you can run straight away.")

# ------------------------------------------------------------------ Crop
with tabs[1]:
    st.subheader("Crop recommendation")
    intro("Enter your soil and climate values. Use the same units as the training dataset.")
    input_col, result_col = st.columns([1.05, 1], gap="large")

    with input_col:
        with st.form("crop_form", border=True):
            st.markdown("**Soil nutrients**")
            n_col, p_col, k_col = st.columns(3)
            nitrogen = n_col.number_input("Nitrogen (N)", min_value=0.0, value=90.0)
            phosphorus = p_col.number_input("Phosphorus (P)", min_value=0.0, value=42.0)
            potassium = k_col.number_input("Potassium (K)", min_value=0.0, value=43.0)
            st.markdown("**Climate**")
            t_col, h_col, r_col = st.columns(3)
            temperature = t_col.number_input("Temperature (°C)", value=20.8)
            humidity = h_col.number_input("Humidity (%)", min_value=0.0, max_value=100.0, value=82.0)
            rainfall = r_col.number_input("Rainfall (dataset units)", min_value=0.0, value=202.9)
            st.markdown("**Soil**")
            ph = st.number_input("Soil pH", min_value=0.0, max_value=14.0, value=6.5)
            crop_submitted = st.form_submit_button("Recommend crop", type="primary", width="stretch")

    with result_col:
        if not crop_submitted:
            placeholder("Your recommendation will appear here.<br>Check the values, then select <b>Recommend crop</b>.")

    if crop_submitted:
        try:
            input_data = pd.DataFrame(
                [[nitrogen, phosphorus, potassium, temperature, humidity, ph, rainfall]],
                columns=FEATURES,
            )
            model = load_crop_model()
            prediction = str(model.predict(input_data)[0])
            input_values = [nitrogen, phosphorus, potassium, temperature, humidity, ph, rainfall]
            top_crops = predict_crop_top_k(input_values, k=3, model=model)
            # Hide options that no tree voted for (0%), they add nothing.
            top_crops = [item for item in top_crops if item["score"] > 0]
            report_results["crop"] = {
                "inputs": dict(zip(FEATURES, input_values)),
                "prediction": prediction,
                "top_k": top_crops,
            }

            with result_col:
                result_banner("Best match for these conditions", pretty(prediction).title())
                with st.container(border=True):
                    st.markdown("**How the top crops compare**")
                    names = [pretty(item["crop"]).title() for item in top_crops]
                    scores = [item["score"] * 100 for item in top_crops]
                    fig, ax = plt.subplots(figsize=(4.6, 0.7 + 0.5 * len(names)))
                    bars = ax.barh(names[::-1], scores[::-1], color=LEAF, height=0.55)
                    ax.bar_label(bars, labels=[f"{score:.1f}%" for score in scores[::-1]], padding=4,
                                 color=SOIL, fontsize=11, fontweight="bold")
                    ax.tick_params(axis="y", labelsize=11, colors=SOIL)
                    ax.tick_params(axis="x", colors=MUTED)
                    ax.set_xlim(0, 112)
                    ax.set_xlabel("Share of the model's 200 trees voting for the crop (%)", color=MUTED)
                    ax.spines[["top", "right"]].set_visible(False)
                    ax.spines[["left", "bottom"]].set_color("#CDB98A")
                    transparent(fig)
                    fig.tight_layout()
                    st.pyplot(fig, clear_figure=True)
                    plt.close(fig)
                    st.caption(
                        "This shows how strongly the model prefers each crop for these values. "
                        "It is not the chance that the crop will succeed in your field."
                    )

            with st.container(border=True):
                st.markdown("#### Why the model chose this crop")
                try:
                    import shap

                    classifier = model.named_steps.get("classifier", model)
                    explainer = shap.TreeExplainer(classifier)
                    explanation = explainer(input_data)
                    values = explanation.values
                    if getattr(values, "ndim", 0) == 3:
                        class_index = list(classifier.classes_).index(prediction)
                        local_explanation = shap.Explanation(
                            values=values[0, :, class_index],
                            base_values=float(explanation.base_values.reshape(-1, len(classifier.classes_))[0, class_index]),
                            data=input_data.iloc[0].to_numpy(),
                            feature_names=FEATURES,
                        )
                    elif getattr(values, "ndim", 0) == 2:
                        local_explanation = shap.Explanation(
                            values=values[0],
                            base_values=float(explanation.base_values.reshape(-1)[0]),
                            data=input_data.iloc[0].to_numpy(),
                            feature_names=FEATURES,
                        )
                    else:
                        raise ValueError("Unsupported SHAP output shape for this model/version.")
                    st.caption("Bars pointing right pushed the model towards this crop; bars pointing left pushed it away.")
                    shap.plots.waterfall(local_explanation, show=False)
                    fig = plt.gcf()
                    transparent(fig)
                    st.pyplot(fig, clear_figure=True)
                    plt.close(fig)
                except Exception as exc:
                    st.warning("The crop prediction worked, but the SHAP explanation could not be drawn.")
                    st.caption(f"Technical detail: {exc}")

                global_plot = ROOT / "reports" / "explainability" / "global_feature_importance.png"
                if global_plot.exists():
                    with st.expander("Which values matter most across all crops"):
                        st.image(str(global_plot), caption="Saved global feature-importance chart")
                st.caption(
                    "SHAP explains how the model behaves. It does not prove agricultural cause and effect "
                    "or guarantee yield."
                )
        except Exception as exc:
            st.error(f"Crop prediction failed: {exc}")

# ------------------------------------------------------------------ Plant health
with tabs[2]:
    st.subheader("Plant health check")
    intro("Upload a clear photo of one tomato leaf, filling most of the frame, in daylight.")
    upload_col, leaf_result_col = st.columns([1, 1], gap="large")

    with upload_col:
        with st.container(border=True):
            uploaded_image = st.file_uploader(
                "Tomato leaf photo (JPG or PNG)",
                type=["jpg", "jpeg", "png"],
                key="leaf_image",
            )
            class_file = ROOT / "models" / "plant_disease" / "class_names.json"
            if class_file.exists():
                class_names = json.loads(class_file.read_text(encoding="utf-8"))
                with st.expander("Categories the model knows"):
                    for name in class_names:
                        st.markdown(f"- {pretty(name)}")

    image = None
    detect_clicked = False
    if uploaded_image is not None:
        try:
            image = Image.open(uploaded_image).convert("RGB")
            with upload_col:
                st.image(image, caption="Your photo", width=330)
                detect_clicked = st.button("Check leaf", type="primary", width="stretch")
        except Exception as exc:
            st.error(f"That file could not be opened as an image: {exc}")
            image = None

    with leaf_result_col:
        if image is None:
            placeholder("Upload a leaf photo to start.")
        elif not detect_clicked:
            placeholder("Photo ready. Select <b>Check leaf</b> to see the result here.")

    if image is not None and detect_clicked:
        try:
            with st.spinner("Checking the leaf..."):
                result = predict_disease(image)
            display_name = pretty(result["predicted_class"])
            with leaf_result_col:
                if result["is_uncertain"]:
                    result_banner("Unclear result", display_name)
                    st.badge("Low confidence", icon=":material/help:", color="gray")
                    st.warning("The model is not sure. Retake the photo with one leaf, in good light, and check again.")
                elif display_name.lower().endswith("healthy"):
                    result_banner("Leaf condition", display_name)
                    st.badge("Healthy", icon=":material/check_circle:", color="green")
                else:
                    result_banner("Possible disease", display_name)
                    st.badge("Disease detected", icon=":material/warning:", color="orange")
                st.metric("Model score", f"{result['confidence'] * 100:.2f}%")
                st.progress(float(max(0.0, min(1.0, result["confidence"]))))
                st.caption(
                    "Results below 60% are marked low confidence. This threshold is provisional, "
                    "and the score is not a verified probability of disease."
                )
                st.caption(
                    "The model knows 10 tomato categories from the PlantVillage dataset. Field photos, other "
                    "crops and other diseases may be misread. Confirm any treatment with an agricultural expert."
                )

            heatmap_image = None
            with st.container(border=True):
                st.markdown("#### Where the model looked")
                try:
                    with st.spinner("Drawing the heatmap..."):
                        heatmap, _ = compute_gradcam(image)
                        heatmap_image = overlay_heatmap(image, heatmap)
                    left_col, right_col = st.columns(2)
                    left_col.image(image, caption="Your photo", width=340)
                    right_col.image(heatmap_image, caption="Grad-CAM heatmap", width=340)
                    st.caption(
                        "Red and yellow areas influenced the result most; blue areas the least. "
                        "The heatmap shows where the model looked, not where the disease is."
                    )
                except Exception as exc:
                    st.info(f"The result is ready, but the heatmap could not be drawn: {exc}")

            report_results["disease"] = {
                "predicted_class": result["predicted_class"],
                "confidence": result["confidence"],
                "is_uncertain": result["is_uncertain"],
                "image": image,
                "heatmap": heatmap_image,
            }
        except Exception as exc:
            st.error(f"The leaf check failed: {exc}")

# ------------------------------------------------------------------ Weather
with tabs[3]:
    st.subheader("Weather and risk")
    intro("Search for your town to see today's weather, the next five days and simple risk flags.")
    search_col, button_col = st.columns([3, 1], vertical_alignment="bottom")
    location = search_col.text_input("Town or city", value="", placeholder="e.g. Kalaburagi", key="weather_location")
    if button_col.button("Get forecast", key="get_weather", type="primary", width="stretch"):
        st.session_state.pop("agris_weather", None)
        report_results.pop("weather", None)
        try:
            with st.spinner("Finding the town and getting the forecast..."):
                place = cached_geocode(location)
                weather = cached_weather(
                    place["latitude"], place["longitude"], place.get("timezone", "auto")
                )
            st.session_state["agris_weather"] = {"place": place, "weather": weather}
            report_results["weather"] = {
                "place": place,
                "weather": weather,
                "risks": build_weather_risks(weather),
            }
            rain_mm = forecast_rain_next_two_days(weather)
            if rain_mm is not None:
                # Fill the irrigation tab's rainfall field (it is drawn later in this run).
                st.session_state["irrigation_rain"] = rain_mm
                st.session_state["irrigation_rain_source"] = place["name"]
                st.toast(f"Added {rain_mm:g} mm of forecast rain to the Irrigation tab.", icon=":material/water_drop:")
        except (WeatherServiceError, ValueError) as exc:
            st.error(str(exc))
        except Exception as exc:
            st.error(f"The forecast could not be loaded: {exc}")

    saved = st.session_state.get("agris_weather")
    if saved:
        place, weather = saved["place"], saved["weather"]
        current, daily = weather["current"], weather["daily"]
        place_line = ", ".join(part for part in (place["name"], place.get("admin1", ""), place.get("country", "")) if part)
        st.markdown(f"### {place_line}")
        st.caption(f"Local time {current.get('time', 'not supplied').replace('T', ', ')} ({weather.get('timezone', place.get('timezone', 'local'))})")
        m1, m2, m3 = st.columns(3)
        m1.metric("Temperature", f"{current.get('temperature_2m', '—')} °C", border=True)
        m2.metric("Relative humidity", f"{current.get('relative_humidity_2m', '—')}%", border=True)
        m3.metric("Rain right now", f"{current.get('precipitation', '—')} mm", border=True)

        forecast_df = pd.DataFrame({
            "Date": pd.to_datetime(daily.get("time", []), errors="coerce"),
            "Min °C": daily.get("temperature_2m_min", []),
            "Max °C": daily.get("temperature_2m_max", []),
            "Rain (mm)": daily.get("precipitation_sum", []),
            "Rain chance": daily.get("precipitation_probability_max", []),
        })
        table_col, flags_col = st.columns([1.5, 1], gap="large")
        with table_col:
            st.markdown("**Next five days**")
            st.dataframe(
                forecast_df,
                width="stretch",
                hide_index=True,
                column_config={
                    "Date": st.column_config.DateColumn(format="ddd D MMM"),
                    "Min °C": st.column_config.NumberColumn(format="%.1f"),
                    "Max °C": st.column_config.NumberColumn(format="%.1f"),
                    "Rain (mm)": st.column_config.NumberColumn(format="%.1f"),
                    "Rain chance": st.column_config.ProgressColumn(
                        min_value=0, max_value=100, format="%d%%", color=SPROUT),
                },
            )
        with flags_col:
            st.markdown("**Risk flags**")
            for risk in build_weather_risks(weather):
                if risk["level"] == "Watch":
                    st.warning(f"**{risk['title']}.** {risk['detail']}", icon=":material/visibility:")
                else:
                    st.info(f"**{risk['title']}.** {risk['detail']}", icon=":material/info:")
            st.caption(
                "Flags use simple fixed thresholds, not crop- or region-specific ones. "
                "Forecasts change; check again before acting. Weather data: Open-Meteo."
            )
    else:
        placeholder("Search for a town to see its weather here.")

# ------------------------------------------------------------------ Fertilizer
with tabs[4]:
    st.subheader("Fertilizer advice")
    intro(
        "Choose each nutrient's rating exactly as it appears on your soil health card or lab report. "
        "The advice never suggests a dose: that needs a lab recommendation for your crop and region."
    )
    fert_input_col, fert_result_col = st.columns([1, 1.25], gap="large")
    with fert_input_col:
        with st.form("fertilizer_form", border=True):
            crop = st.text_input("Crop", value="Tomato")
            n_status = st.selectbox("Nitrogen (N)", ["Not tested", "Low", "Medium", "High"])
            p_status = st.selectbox("Phosphorus (P)", ["Not tested", "Low", "Medium", "High"])
            k_status = st.selectbox("Potassium (K)", ["Not tested", "Low", "Medium", "High"])
            fertilizer_submit = st.form_submit_button("Get fertilizer advice", type="primary", width="stretch")
    with fert_result_col:
        if fertilizer_submit:
            try:
                advice = fertilizer_advisory(crop, {
                    "Nitrogen (N)": n_status,
                    "Phosphorus (P)": p_status,
                    "Potassium (K)": k_status,
                })
                report_results["fertilizer"] = advice
                st.markdown(f"#### Advice for {advice['crop']}")
                status_colors = {"Low": "orange", "Medium": "green", "High": "blue", "Not tested": "gray"}
                for item in advice["items"]:
                    with st.container(border=True):
                        name_col, badge_col = st.columns([3, 1], vertical_alignment="center")
                        name_col.markdown(f"**{item['nutrient']}**")
                        with badge_col:
                            st.badge(item["status"], color=status_colors.get(item["status"], "gray"))
                        st.write(item["guidance"])
                st.info(advice["principle"])
                st.caption(advice["source"])
            except ValueError as exc:
                st.error(str(exc))
        else:
            placeholder("Choose the ratings from your soil health card, then select <b>Get fertilizer advice</b>.")

# ------------------------------------------------------------------ Irrigation
with tabs[5]:
    st.subheader("Irrigation advice")
    intro("Tell us your crop stage and how the soil feels at root depth. We combine that with the rain expected soon.")
    irr_input_col, irr_result_col = st.columns([1, 1.25], gap="large")
    with irr_input_col:
        with st.form("irrigation_form", border=True):
            irrigation_crop = st.text_input("Crop", value="Tomato")
            stage = st.selectbox(
                "Crop stage",
                ["Establishment", "Vegetative", "Flowering/Fruiting", "Maturity"],
            )
            moisture = st.selectbox(
                "Soil at root depth feels",
                ["Unknown", "Dry", "Moist", "Wet / waterlogged"],
            )
            forecast_rain = st.number_input(
                "Rain expected in the next 24–48 hours (mm)",
                min_value=0.0,
                key="irrigation_rain",
                help="Filled in automatically when you get a forecast in the Weather tab; you can change it. "
                     "20 mm or more counts as meaningful rain in this prototype.",
            )
            rain_source = st.session_state.get("irrigation_rain_source")
            if rain_source:
                st.caption(f"Filled in from the {rain_source} forecast for today and tomorrow. You can change it.")
            else:
                st.caption("Get a forecast in the Weather tab to fill this in automatically.")
            irrigation_submit = st.form_submit_button("Get irrigation advice", type="primary", width="stretch")
    with irr_result_col:
        if irrigation_submit:
            try:
                advice = irrigation_advisory(irrigation_crop, stage, moisture, forecast_rain)
                report_results["irrigation"] = advice
                headline, _, rest = advice["recommendation"].partition(". ")
                result_banner(f"{advice['crop']}, {advice['stage'].lower()} stage", headline.rstrip("."))
                if rest:
                    st.write(rest)
                st.markdown(f"**Why:** {advice['reason']}")
                st.caption(advice["limitation"])
                st.caption(
                    "This is not a measured irrigation schedule. Check the soil at root depth and follow "
                    "local advice for your crop stage and soil before watering."
                )
            except ValueError as exc:
                st.error(str(exc))
        else:
            placeholder("Describe your field, then select <b>Get irrigation advice</b>.")

# ------------------------------------------------------------------ Report
with tabs[6]:
    st.subheader("Session report")
    intro("Download one PDF with the results of every tab you have used. Run a tab again to update its section.")
    done = sum(1 for key in SECTION_TITLES if report_results.get(key))
    report_col, download_col = st.columns([1.4, 1], gap="large")
    with report_col:
        st.progress(done / len(SECTION_TITLES), text=f"{done} of {len(SECTION_TITLES)} sections ready")
        for key, title in SECTION_TITLES.items():
            if report_results.get(key):
                st.markdown(f":green[:material/check_circle:] {title}")
            else:
                st.markdown(f":gray[:material/radio_button_unchecked:] {title} :gray[(not run yet)]")
    with download_col:
        if report_results:
            try:
                pdf_bytes = build_report_pdf(report_results)
                with st.container(border=True):
                    st.markdown("**Your report is ready**")
                    st.caption("A4 PDF with a summary, the charts, the leaf heatmap and all advice.")
                    st.download_button(
                        "Download PDF report",
                        data=pdf_bytes,
                        file_name=f"agrismart_report_{datetime.now():%Y%m%d_%H%M}.pdf",
                        mime="application/pdf",
                        type="primary",
                        icon=":material/download:",
                        width="stretch",
                    )
            except Exception as exc:
                st.error(f"The report could not be created: {exc}")
        else:
            placeholder("Use at least one tab, for example <b>Crop</b>, and your report will be ready here.")

# ------------------------------------------------------------------ Sidebar
# Drawn last so it reflects results produced in this run.
with st.sidebar:
    st.markdown("### AgriSmart")
    st.caption("Crop, leaf and weather advice for your field, with the reasoning shown.")
    done = sum(1 for key in SECTION_TITLES if report_results.get(key))
    st.markdown("**This session**")
    st.progress(done / len(SECTION_TITLES), text=f"{done} of {len(SECTION_TITLES)} tabs used")
    for key, title in SECTION_TITLES.items():
        icon = ":green[:material/check_circle:]" if report_results.get(key) else ":gray[:material/radio_button_unchecked:]"
        st.markdown(f"{icon} {title}")
    with st.expander("How to use AgriSmart"):
        st.markdown(
            "1. **Crop**: enter soil and climate values.\n"
            "2. **Plant health**: upload a tomato leaf photo.\n"
            "3. **Weather**: search your town. The rain forecast is added to Irrigation.\n"
            "4. **Fertilizer** and **Irrigation**: get advice for your field.\n"
            "5. **Report**: download everything as a PDF."
        )
    st.caption(
        "AgriSmart is an academic prototype. Its advice does not replace a soil test, "
        "your local KVK or Department of Agriculture, or a qualified agronomist."
    )

st.markdown(
    '<div class="agri-footer">AgriSmart is an academic AI and data science prototype. '
    "Weather data from Open-Meteo. Check advice with local experts before acting on it.</div>",
    unsafe_allow_html=True,
)
