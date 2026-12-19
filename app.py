"""
Interactive demo: "Will this indie game succeed on Steam?"

Run from the project folder (after notebook 03 has saved the model):
    python app.py
then open the local address it prints (usually http://127.0.0.1:7860).
"""
import json
import os
import sys
from pathlib import Path

import gradio as gr
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MODEL_DIR = Path("model")
FIG_DIR = Path("figures")
DATA_DIR = Path("data")

model = joblib.load(MODEL_DIR / "final_model.joblib")
meta = json.loads((MODEL_DIR / "model_meta.json").read_text(encoding="utf-8"))

NUMERIC, BINARY = meta["numeric"], meta["binary"]
THRESHOLD, BASE_RATE = meta["threshold"], meta["base_rate"]

# Human-readable labels for the multi-choice inputs (column name -> label)
PRETTY = {"Rpg": "RPG", "Co op": "Co-op", "Online co op": "Online Co-op", "Multi player": "Multi-player",
          "Single player": "Single-player", "In app purchases": "In-App Purchases", "Pvp": "PvP",
          "Online pvp": "Online PvP", "Free To Play": "Free to Play"}

def pretty(text):
    return PRETTY.get(text, text)

GENRES = {c: pretty(c.replace("genre_", "").replace("_", " ").title()) for c in meta["genre_cols"]}
CATEGORIES = {c: pretty(c.replace("cat_", "").replace("_", " ").capitalize()) for c in meta["cat_cols"]}
TAGS = meta["tag_labels"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def readable(col):
    # Turn a feature column name into a short label for the explanation chart
    for prefix, label in [("genre_", "Genre: "), ("cat_", "Feature: "), ("tag_", "Tag: ")]:
        if col.startswith(prefix):
            names = {**GENRES, **CATEGORIES, **TAGS}
            return label + names.get(col, col[len(prefix):])
    return {"log_price_usd": "Price", "log_n_languages": "Number of languages",
            "n_full_audio": "Fully voiced languages", "log_n_screenshots": "Screenshots",
            "log_n_movies": "Trailers / videos", "log_desc_words": "Description length",
            "short_desc_words": "Short description length", "log_dev_prior_games": "Developer's previous games",
            "required_age": "Age rating", "release_month": "Release month",
            "release_dayofweek": "Release weekday", "is_free": "Free to play",
            "platform_mac": "macOS version", "platform_linux": "Linux version",
            "has_website": "Has a website", "self_published": "Self-published",
            "release_q4": "Released in Oct-Dec", "age_restricted": "Age-restricted (16+)",
            "ctrl_full": "Full controller support", "ctrl_partial": "Partial controller support"}.get(col, col)


def build_row(price, is_free, n_languages, n_full_audio, n_screenshots, n_movies, desc_words,
              short_description, dev_prior_games, required_age, month, weekday, mac, linux,
              has_website, self_published, controller, genres, categories, tags):
    # Build ONE input row exactly like make_X() in notebook 03
    month_num = MONTHS.index(month) + 1
    row = {
        "log_price_usd": np.log1p(0.0 if is_free else price),
        "log_n_languages": np.log1p(n_languages),
        "n_full_audio": n_full_audio,
        "log_n_screenshots": np.log1p(n_screenshots),
        "log_n_movies": np.log1p(n_movies),
        "log_desc_words": np.log1p(desc_words),
        "short_desc_words": len(short_description.split()),
        "log_dev_prior_games": np.log1p(dev_prior_games),
        "required_age": float(required_age),
        "release_month": month_num,
        "release_dayofweek": DAYS.index(weekday),
        "is_free": float(is_free),
        "platform_mac": float(mac),
        "platform_linux": float(linux),
        "has_website": float(has_website),
        "self_published": float(self_published),
        "release_q4": float(month_num >= 10),
        "age_restricted": float(int(required_age) >= 16),
        "ctrl_full": float(controller == "Full"),
        "ctrl_partial": float(controller == "Partial"),
    }
    chosen = set(genres) | set(categories) | set(tags)
    for col, label in {**GENRES, **CATEGORIES, **TAGS}.items():
        row[col] = float(label in chosen)
    X = pd.DataFrame([row])
    for col in NUMERIC + BINARY:               # any column the model knows but the form doesn't set
        if col not in X:
            X[col] = meta["baseline"].get(col, 0.0)
    return X[NUMERIC + BINARY].astype(float)


def explain(X, p):
    # "What if this feature were typical?" -> change in probability (model-agnostic)
    effects = {}
    for col in NUMERIC + BINARY:
        typical = meta["baseline"][col]
        if np.isclose(X.at[0, col], typical):
            continue
        X2 = X.copy()
        X2.at[0, col] = typical
        effects[readable(col)] = p - model.predict_proba(X2)[0, 1]
    top = pd.Series(effects, dtype=float).sort_values(key=np.abs, ascending=False).head(8).sort_values()
    fig, ax = plt.subplots(figsize=(7, 4))
    if len(top):
        ax.barh(top.index, top.values * 100, color=["#e03131" if v < 0 else "#2f9e44" for v in top.values])
        ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Effect on the success score (points out of 100)")
    ax.set_title("What drives this prediction (vs. a typical game)")
    fig.tight_layout()
    return fig


def predict(*inputs):
    X = build_row(*inputs)
    p = float(model.predict_proba(X)[0, 1])
    flagged = p >= THRESHOLD
    verdict = "✅ **Flagged as likely successful**" if flagged else "❌ **Not flagged as likely successful**"
    s = meta["test_scores"]
    text = (f"## Success score: {p * 100:.0f} / 100\n"
            f"{verdict} (games scoring {THRESHOLD * 100:.0f}+ are flagged).\n\n"
            f"On the test period, **{s['Precision']:.0%}** of the games the model flagged were actually successful "
            f"(precision), and it found **{s['Recall']:.0%}** of all successful games (recall). "
            f"Overall, **{BASE_RATE:.0%}** of indie games in the training data were successful "
            f"(≥ 50 reviews and ≥ 80 % positive).\n\n"
            f"*The score is not a calibrated probability: class weighting during training shifts scores upward. "
            f"These are statistical associations learned from past games, not guarantees or proven causes.*")
    return text, explain(X, p)


with gr.Blocks(title="Indie Game Success Predictor") as demo:
    gr.Markdown("# 🎮 Will this indie game succeed on Steam?\n"
                "Enter what is known **on launch day**. The model was trained on indie games released "
                f"up to {meta['train_period_end']} (best model: **{meta['best_model']}**).")
    with gr.Tab("Predict"):
        with gr.Row():
            with gr.Column():
                gr.Markdown("### Store page")
                price = gr.Number(value=9.99, label="Regular price (USD)", minimum=0)
                is_free = gr.Checkbox(label="Free to play")
                short_description = gr.Textbox(label="Short description (only its length is used)", lines=3,
                                               value="A cozy puzzle adventure about a lost cat.")
                desc_words = gr.Slider(0, 2000, value=250, step=10, label="Words in the full description")
                n_screenshots = gr.Slider(0, 40, value=8, step=1, label="Screenshots")
                n_movies = gr.Slider(0, 10, value=1, step=1, label="Trailers / videos")
                has_website = gr.Checkbox(label="Has an official website", value=True)
            with gr.Column():
                gr.Markdown("### Reach & release")
                n_languages = gr.Slider(1, 30, value=3, step=1, label="Supported languages")
                n_full_audio = gr.Slider(0, 30, value=1, step=1, label="Languages with full audio")
                mac = gr.Checkbox(label="macOS version")
                linux = gr.Checkbox(label="Linux version")
                controller = gr.Radio(["None", "Partial", "Full"], value="None", label="Controller support")
                required_age = gr.Dropdown([0, 13, 16, 18], value=0, label="Age rating")
                month = gr.Dropdown(MONTHS, value="March", label="Release month")
                weekday = gr.Dropdown(DAYS, value="Thursday", label="Release weekday")
                dev_prior_games = gr.Slider(0, 20, value=0, step=1, label="Developer's previous games on Steam")
                self_published = gr.Checkbox(label="Self-published", value=True)
        with gr.Row():
            genres = gr.CheckboxGroup(sorted(GENRES.values()), label="Genres")
            categories = gr.CheckboxGroup(sorted(CATEGORIES.values()), label="Steam features")
        tags = gr.CheckboxGroup(sorted(TAGS.values()), label="Store tags")
        button = gr.Button("Predict", variant="primary")
        with gr.Row():
            result = gr.Markdown()
            chart = gr.Plot()
        inputs = [price, is_free, n_languages, n_full_audio, n_screenshots, n_movies, desc_words,
                  short_description, dev_prior_games, required_age, month, weekday, mac, linux,
                  has_website, self_published, controller, genres, categories, tags]
        button.click(predict, inputs=inputs, outputs=[result, chart])

    with gr.Tab("Model results"):
        scores = meta["test_scores"]
        gr.Markdown("### Performance on the test period (games the model never saw)\n" +
                    " | ".join(f"**{k}**: {v}" for k, v in scores.items()))
        if (DATA_DIR / "model_comparison.csv").exists():
            gr.Markdown("### Model comparison (validation period)")
            gr.Dataframe(pd.read_csv(DATA_DIR / "model_comparison.csv").round(3))
        figures = sorted(str(p) for p in FIG_DIR.glob("*.png"))
        if figures:
            gr.Gallery(figures, label="Figures from the analysis", columns=3, height="auto")

    with gr.Tab("About"):
        gr.Markdown(
            "**Data:** Steam store search (dynamic page, Selenium + hidden JSON endpoint), Steam store "
            "`appdetails` and the official Steam Web API (review totals).\n\n"
            "**Success** = at least 50 reviews and at least 80 % positive.\n\n"
            "**Limitations:** only English-supporting indie games visible to logged-out users; some "
            "launch-day information was collected later; reviews are a proxy for sales.")

if __name__ == "__main__":
    if "PORT" in os.environ:                          # on a hosting service such as Render
        demo.launch(server_name="0.0.0.0", server_port=int(os.environ["PORT"]))
    else:                                             # on your computer, or in Colab with a public link
        demo.launch(share="google.colab" in sys.modules)