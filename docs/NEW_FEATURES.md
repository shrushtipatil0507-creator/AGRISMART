# New features: how they work

This document explains the four features added to AgriSmart: what each one does, where its code is, and how it works step by step.

| Feature | Code | Tests |
|---|---|---|
| Top crop matches | `src/predict_crop.py` → `predict_crop_top_k` | `tests/test_crop_prediction.py` |
| Grad-CAM heatmap | `src/gradcam.py` | `tests/test_gradcam.py` |
| Weather → irrigation link | `src/weather_service.py` → `forecast_rain_next_two_days` | `tests/test_weather_service.py` |
| PDF session report | `src/report.py` → `build_report_pdf` | `tests/test_report.py` |

The Streamlit wiring for all four is in `app.py`.

---

## 1. Top crop matches

**What the user sees:** after "Recommend crop", a bar chart of up to three crops with a percentage for each (for the default inputs: Rice 93.5%, Jute 6.5%).

**How it works:**
1. The crop model is a Random Forest of 200 decision trees. Each tree votes for one crop.
2. `model.predict_proba(...)` returns, for every one of the 22 crops, the share of trees that voted for it. The shares add up to 1.
3. `np.argsort(scores)[::-1][:k]` sorts those scores from highest to lowest and keeps the first `k` (3).
4. The app hides crops with 0% (no tree voted for them) and draws the rest as a horizontal bar chart with matplotlib.

**Why it is useful:** a single answer hides how sure the model is. If the top two crops are 52% and 45%, both are reasonable options; if the top crop is 99%, the model is very confident.

**Important limit:** the percentage is the share of trees voting, not a calibrated probability that the crop will grow well in a real field.

The input checks (exactly 7 numbers, all finite) were moved into a shared helper, `_to_input_frame`, so `predict_crop` and `predict_crop_top_k` validate inputs the same way.

---

## 2. Grad-CAM heatmap

**What the user sees:** after "Check leaf", the uploaded leaf next to a copy coloured from blue (little influence) to red (most influence on the prediction).

**Why it was added:** the project already explained the crop model with SHAP, but the leaf model was a black box. Grad-CAM (Selvaraju et al., 2017) is a standard way to explain image CNNs.

**How it works (`compute_gradcam`):**
1. The saved model has two parts: the MobileNetV2 **base** (convolutional layers) and a small **head** (global average pooling → dropout → dense layer with 10 outputs). `_split_model` finds the two parts.
2. The image is prepared exactly as for prediction (`prepare_image`: resize to 224×224, MobileNetV2 preprocessing).
3. The base turns the image into **feature maps**: a 7×7 grid with 1280 channels. Each cell of the grid corresponds to a region of the leaf.
4. Inside `tf.GradientTape`, the head turns the feature maps into a score for each class. We use the score **before softmax** (the "logit"): when the model is 99% sure, softmax is almost flat and its gradients become nearly zero.
5. `tape.gradient` measures how much the predicted class's score would change if each feature-map value changed.
6. Averaging those gradients over the 7×7 grid gives one **importance weight per channel**.
7. The weighted sum of the 1280 channels, keeping only positive values (`relu`), gives a 7×7 heatmap. It is divided by its maximum so values run from 0 to 1.

**Drawing it (`overlay_heatmap`):** the 7×7 heatmap is scaled up to the image size, coloured with matplotlib's "jet" colour map, and blended 45% over the original image.

**Important limit:** the heatmap shows where the model looked, not where the disease is. If the model focused on the background, that is a warning sign about the model, not about the leaf.

`predict_disease` now uses the same `prepare_image` helper, so the prediction and the heatmap always use identical input.

---

## 3. Weather → irrigation link

**What the user sees:** after getting a forecast in the **Weather** tab, the **Irrigation** tab's "Expected rainfall over the next 24–48 hours" field is already filled in, with a note naming the town. The user can still change the number.

**How it works:**
1. `forecast_rain_next_two_days(weather)` adds the first two values of the forecast's daily `precipitation_sum`: today and tomorrow. Missing values are skipped; if there are none it returns `None`.
2. When a forecast succeeds, `app.py` stores the result in `st.session_state["irrigation_rain"]`.
3. The irrigation number box uses `key="irrigation_rain"`. In Streamlit, a widget with a key shows whatever value is stored under that key in `st.session_state`, so it appears filled in.
4. This works because the Weather tab's code runs before the Irrigation tab's code in the same script run.

**Why it is useful:** before, the user had to read the rain total in one tab and type it into another. Now the two modules work together, and the irrigation rule (defer irrigation if 20 mm or more is forecast) uses real forecast data.

---

## 4. PDF session report

**What the user sees:** a **📄 Report** tab with a progress bar, a checklist of which modules have been run, and a **Download PDF report** button.

**How it works:**
1. Each tab saves its result in one dictionary, `st.session_state["report_results"]`, under its own key: `crop`, `disease`, `weather`, `fertilizer`, `irrigation`. Running a module again replaces its entry; a failed weather search removes the old weather entry.
2. `build_report_pdf(results)` uses the **fpdf2** library to write an A4 PDF: a title, the date, a disclaimer, then one section per result. Sections that were not run are listed at the end.
3. The disease section includes the uploaded leaf and its Grad-CAM heatmap side by side; the weather section includes a five-day table.
4. The PDF's built-in fonts only support Latin-1 characters, so `_clean` replaces characters such as "—" and "→" with plain equivalents first.
5. `st.download_button` sends the PDF bytes to the browser with a file name like `agrismart_report_20261220_0215.pdf`.

**New dependency:** `fpdf2==2.9.0` (added to `requirements.txt` and `requirements-lock.txt`).

---

## Demo script

1. **Crop** → submit the default values → point out Rice 93.5% vs Jute 6.5%.
2. **Plant health** → upload `sample_leaf.jpg` → **Check leaf** → show the heatmap concentrated on the leaf, not the background.
3. **Weather** → enter a town → then open **Irrigation** and show the pre-filled rainfall.
4. **Fertilizer** and **Irrigation** → generate guidance.
5. **Report** → all items ticked → download and open the PDF.

## Questions you may be asked

- **Why use the logit and not the softmax output for Grad-CAM?** Softmax saturates near 100%, so its gradients become nearly zero for confident predictions and the heatmap goes blank or noisy.
- **Why is the heatmap blurry?** It comes from a 7×7 grid and is scaled up to the image size; each cell covers about 32×32 pixels of the 224×224 input.
- **Is 93.5% a probability that rice will succeed?** No. It is the share of the forest's 200 trees that voted for rice.
- **What happens if the weather service fails?** The irrigation field keeps its current value, the old forecast disappears from the screen and from the report, and the user sees the error.
- **How do you know it works?** `python -m unittest discover -s tests -v` runs 27 tests, 13 of them for these features.
