"""
Interactive demo: predicting indie game success on Steam from launch-day information.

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
REPO_URL = "https://github.com/h-nare/steam-indie-success"   # change if your repository has another name

model = joblib.load(MODEL_DIR / "final_model.joblib")
meta = json.loads((MODEL_DIR / "model_meta.json").read_text(encoding="utf-8"))

NUMERIC, BINARY = meta["numeric"], meta["binary"]
THRESHOLD, BASE_RATE = meta["threshold"], meta["base_rate"]
SCORES = meta["test_scores"]

# Colours shared by the page and the chart
BLUE, GREEN, RED, INK, MUTED = "#1F5BD6", "#2F7D4F", "#B4443A", "#14213D", "#5B6475"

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
            "release_q4": "Released in Oct–Dec", "age_restricted": "Age-restricted (16+)",
            "ctrl_full": "Full controller support", "ctrl_partial": "Partial controller support"}.get(col, col)


def build_row(price, is_free, n_languages, n_full_audio, n_screenshots, n_movies, desc_words,
              short_description, dev_prior_games, required_age, month, weekday, mac, linux,
              has_website, self_published, controller, genres, categories, tags):
    # Build ONE input row exactly like make_X() in notebook 03
    month_num = MONTHS.index(month) + 1
    row = {
        "log_price_usd": np.log1p(0.0 if is_free else (price or 0.0)),
        "log_n_languages": np.log1p(n_languages),
        "n_full_audio": n_full_audio,
        "log_n_screenshots": np.log1p(n_screenshots),
        "log_n_movies": np.log1p(n_movies),
        "log_desc_words": np.log1p(desc_words),
        "short_desc_words": len((short_description or "").split()),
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
    # "What if this feature were typical?" -> change in the score (works for any model)
    effects = {}
    for col in NUMERIC + BINARY:
        typical = meta["baseline"][col]
        if np.isclose(X.at[0, col], typical):
            continue
        X2 = X.copy()
        X2.at[0, col] = typical
        effects[readable(col)] = (p - model.predict_proba(X2)[0, 1]) * 100
    top = pd.Series(effects, dtype=float)
    top = top[top.abs() >= 0.5].sort_values(key=np.abs, ascending=False).head(8).sort_values()

    fig, ax = plt.subplots(figsize=(5.2, 0.48 * max(len(top), 3) + 1.1), dpi=110)
    if len(top):
        colors = [GREEN if v > 0 else RED for v in top.values]
        ax.barh(top.index, top.values, color=colors, height=0.6)
        for i, v in enumerate(top.values):
            ax.text(v + (0.4 if v > 0 else -0.4), i, f"{v:+.0f}", va="center",
                    ha="left" if v > 0 else "right", fontsize=11, color=INK)
        lim = max(abs(top.values).max() * 1.35, 5)
        ax.set_xlim(-lim, lim)
        ax.axvline(0, color=MUTED, lw=0.8)
    else:
        ax.text(0.5, 0.5, "All inputs are close to a typical game.", ha="center", va="center",
                transform=ax.transAxes, color=MUTED, fontsize=11)
        ax.set_yticks([])
    ax.set_xlabel("Points vs. a typical game", fontsize=10.5, color=MUTED)
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0, labelsize=11, labelcolor=INK)
    ax.tick_params(axis="x", labelsize=9, labelcolor=MUTED)
    ax.grid(axis="x", color="#E6E8EE", lw=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    return fig


def result_card(p):
    score = p * 100
    flagged = p >= THRESHOLD
    badge = ("<span class='badge good'>Above the success threshold</span>" if flagged
             else "<span class='badge low'>Below the success threshold</span>")
    return f"""
<div class='card result'>
  <div class='label'>Success score</div>
  <div class='score'>{score:.0f}<span>/ 100</span></div>
  <div class='bar'><div class='fill' style='width:{min(score, 100):.0f}%'></div>
       <div class='mark' style='left:{THRESHOLD * 100:.0f}%'></div></div>
  <div class='bar-legend'><span>0</span><span class='t' style='left:{min(max(THRESHOLD * 100, 12), 88):.0f}%'>threshold {THRESHOLD * 100:.0f}</span><span>100</span></div>
  {badge}
  <p>On games released after the training period, <b>{SCORES['Precision']:.0%}</b> of the games above the
  threshold were successful, against <b>{BASE_RATE:.0%}</b> of all indie games. The model found
  <b>{SCORES['Recall']:.0%}</b> of the successful games.</p>
  <p class='note'>The score ranks games; it is not a calibrated probability. It reflects patterns in past
  games, not causes or guarantees.</p>
</div>"""


def predict(*inputs):
    X = build_row(*inputs)
    p = float(model.predict_proba(X)[0, 1])
    return result_card(p), explain(X, p)


def comparison_table():
    path = DATA_DIR / "model_comparison.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    df["model"] = [m + " (selected)" if m == meta["best_model"] else m for m in df["model"]]
    df = df.rename(columns={"model": "Model", "Overfit gap": "Train–valid gap", "Fit time (s)": "Fit time (s)"})
    for c in df.columns[1:]:
        df[c] = df[c].map(lambda v: f"{v:.3f}" if c != "Fit time (s)" else f"{v:.2f}")
    return df


# Figures shown in the "Model results" tab: one row per list, each with its caption
FIGURE_ROWS = [
    [("model_comparison.png", "Validation performance of the six models; the dashed line is random guessing."),
     ("permutation_importance.png", "Permutation importance: how much the test PR-AUC drops when a feature is shuffled.")],
    [("final_test_evaluation.png", "Selected model on the test period: confusion matrix, ROC curve and precision–recall curve.")],
    [("logreg_coefficients.png", "Logistic regression coefficients: green raises the odds of success, red lowers them."),
     ("bivariate_rates.png", "Success rate by price, number of languages, screenshots and developer experience.")],
    [("univariate.png", "Target balance and the distributions of price, languages and reviews."),
     ("correlation_heatmap.png", "Spearman correlations between the numeric features and success.")],
]


CSS = f"""
.gradio-container {{ max-width: 1180px !important; margin: 0 auto; }}
.header {{ padding: 8px 0 4px; }}
.header .eyebrow {{ color: {BLUE}; font-weight: 600; font-size: 13px; letter-spacing: .06em; text-transform: uppercase; }}
.header h1 {{ font-size: 30px; margin: 6px 0 6px; color: {INK}; }}
.header p {{ color: {MUTED}; font-size: 15px; margin: 0; max-width: 760px; }}
.stats {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin: 18px 0 4px; }}
.stat {{ border: 1px solid #E3E6EC; border-radius: 10px; padding: 12px 14px; background: #fff; }}
.stat .v {{ font-size: 22px; font-weight: 650; color: {INK}; }}
.stat .k {{ font-size: 12.5px; color: {MUTED}; margin-top: 2px; }}
.section-title {{ font-weight: 600; color: {INK}; font-size: 15px; margin: 4px 0 -4px; }}
.card {{ border: 1px solid #E3E6EC; border-radius: 12px; padding: 18px 20px; background: #fff; }}
.result .label {{ font-size: 13px; color: {MUTED}; text-transform: uppercase; letter-spacing: .05em; }}
.result .score {{ font-size: 48px; font-weight: 700; color: {INK}; line-height: 1.1; }}
.result .score span {{ font-size: 18px; font-weight: 500; color: {MUTED}; margin-left: 6px; }}
.result .bar {{ position: relative; height: 10px; background: #EEF0F4; border-radius: 6px; margin: 12px 0 4px; }}
.result .fill {{ height: 100%; background: {BLUE}; border-radius: 6px; }}
.result .mark {{ position: absolute; top: -4px; width: 2px; height: 18px; background: {INK}; }}
.result .bar-legend {{ position: relative; display: flex; justify-content: space-between; font-size: 11.5px; color: {MUTED}; margin-bottom: 12px; }}
.result .bar-legend .t {{ position: absolute; transform: translateX(-50%); white-space: nowrap; }}
.fig-caption {{ color: {MUTED}; font-size: 13px; margin: 2px 4px 14px; }}
table td, table th {{ font-family: inherit !important; }}
.result p {{ font-size: 14px; color: {INK}; margin: 10px 0 0; }}
.result .note {{ font-size: 12.5px; color: {MUTED}; }}
.badge {{ display: inline-block; padding: 4px 10px; border-radius: 999px; font-size: 13px; font-weight: 600; }}
.badge.good {{ background: #E5F2EA; color: {GREEN}; }}
.badge.low {{ background: #F7E9E7; color: {RED}; }}
.placeholder {{ color: {MUTED}; font-size: 14px; }}
footer {{ display: none !important; }}
"""

# Always open in light mode, so the white figures do not sit on a dark page
FORCE_LIGHT = """
() => {
  const url = new URL(window.location);
  if (url.searchParams.get('__theme') !== 'light') {
    url.searchParams.set('__theme', 'light');
    window.location.replace(url.href);
  }
}
"""

THEME = gr.themes.Base(
    primary_hue=gr.themes.Color(c50="#EEF3FD", c100="#DCE6FB", c200="#B9CDF7", c300="#8DAEF0",
                                c400="#5B88E6", c500=BLUE, c600="#1A4FBC", c700="#164299",
                                c800="#123677", c900="#0E2A5C", c950="#0A1E42"),
    neutral_hue="slate",
    font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"],
    radius_size="md",
).set(body_background_fill="#F7F8FA", block_border_width="1px", block_shadow="none")

HEADER = f"""
<div class='header'>
  <div class='eyebrow'>Machine learning project · Steam indie games</div>
  <h1>Indie game success predictor</h1>
  <p>Estimates how likely an indie game is to succeed on Steam (at least 50 reviews and 80 % positive),
  using only information available on launch day. Model: {meta['best_model'].lower()}, trained on games released
  up to {meta['train_period_end'][:7].replace('-', '/')}.</p>
  <div class='stats'>
    <div class='stat'><div class='v'>{SCORES['PR-AUC']:.2f}</div><div class='k'>Test PR-AUC (random guessing {BASE_RATE:.2f})</div></div>
    <div class='stat'><div class='v'>{SCORES['ROC-AUC']:.2f}</div><div class='k'>Test ROC-AUC</div></div>
    <div class='stat'><div class='v'>{SCORES['Recall']:.0%}</div><div class='k'>Successful games found</div></div>
    <div class='stat'><div class='v'>{BASE_RATE:.0%}</div><div class='k'>Base success rate</div></div>
  </div>
</div>"""

ABOUT = f"""
### Question
Can we predict, using only information available on launch day, whether an indie game on Steam will become successful?

### Data
- **Steam store search** (a dynamic page): Selenium shows that games load with JavaScript while scrolling; the
  underlying JSON endpoint was then queried directly for the full index of indie games.
- **Store `appdetails`**: price, languages, platforms, genres, Steam features, media and descriptions.
- **Steam Web API** (`IUserReviewsService`): review totals, used only for the target.

### Method
- **Success** = at least 50 reviews and at least 80 % positive.
- Post-launch information (reviews, Metacritic, DLC, trading cards, player-voted tags) is excluded to avoid leakage.
- **Time-based split:** trained on older games, tested once on the newest ones.
- **Six models** compared by PR-AUC on a validation period: logistic regression, Naive Bayes, k-NN, decision tree,
  random forest and a neural network.
- Logistic regression was selected: close to the best validation score, much less overfitting, and interpretable.

### Limitations
- Only English-supporting indie games visible to logged-out users.
- Store pages were collected after launch, not on launch day.
- Reviews are a proxy for sales.

[Source code and notebooks]({REPO_URL})
"""

with gr.Blocks(title="Indie game success predictor") as demo:
    gr.HTML(HEADER)

    with gr.Tab("Predict"):
        with gr.Row(equal_height=False):
            with gr.Column(scale=3):
                gr.HTML("<div class='section-title'>Store page</div>")
                with gr.Group():
                    with gr.Row():
                        price = gr.Number(value=9.99, label="Regular price (USD)", minimum=0)
                        is_free = gr.Checkbox(label="Free to play")
                    short_description = gr.Textbox(label="Short description (only its length is used)", lines=2,
                                                   value="A cozy puzzle adventure about a lost cat.")
                    desc_words = gr.Slider(0, 2000, value=250, step=10, label="Words in the full description")
                    with gr.Row():
                        n_screenshots = gr.Slider(0, 40, value=8, step=1, label="Screenshots")
                        n_movies = gr.Slider(0, 10, value=1, step=1, label="Trailers / videos")
                    has_website = gr.Checkbox(label="Has an official website", value=True)

                gr.HTML("<div class='section-title'>Reach and release</div>")
                with gr.Group():
                    with gr.Row():
                        n_languages = gr.Slider(1, 30, value=3, step=1, label="Supported languages")
                        n_full_audio = gr.Slider(0, 30, value=1, step=1, label="Languages with full audio")
                    with gr.Row():
                        mac = gr.Checkbox(label="macOS version")
                        linux = gr.Checkbox(label="Linux version")
                    controller = gr.Radio(["None", "Partial", "Full"], value="None", label="Controller support")
                    with gr.Row():
                        required_age = gr.Dropdown([0, 13, 16, 18], value=0, label="Age rating")
                        month = gr.Dropdown(MONTHS, value="March", label="Release month")
                        weekday = gr.Dropdown(DAYS, value="Thursday", label="Release weekday")
                    with gr.Row():
                        dev_prior_games = gr.Slider(0, 20, value=0, step=1, label="Developer's previous games on Steam")
                        self_published = gr.Checkbox(label="Self-published", value=True)

                gr.HTML("<div class='section-title'>Genres, Steam features and tags</div>")
                with gr.Group():
                    genres = gr.CheckboxGroup(sorted(GENRES.values()), label="Genres")
                    categories = gr.CheckboxGroup(sorted(CATEGORIES.values()), label="Steam features")
                    tags = gr.CheckboxGroup(sorted(TAGS.values()), label="Store tags")

            with gr.Column(scale=2):
                button = gr.Button("Estimate success", variant="primary", size="lg")
                result = gr.HTML("<div class='card placeholder'>Fill in the form and press "
                                 "<b>Estimate success</b>.</div>")
                gr.HTML("<div class='section-title'>What drives this score</div>")
                chart = gr.Plot(show_label=False)

        inputs = [price, is_free, n_languages, n_full_audio, n_screenshots, n_movies, desc_words,
                  short_description, dev_prior_games, required_age, month, weekday, mac, linux,
                  has_website, self_published, controller, genres, categories, tags]
        button.click(predict, inputs=inputs, outputs=[result, chart])
        demo.load(predict, inputs=inputs, outputs=[result, chart])      # show an example on start

    with gr.Tab("Model results"):
        table = comparison_table()
        if table is not None:
            gr.HTML("<div class='section-title'>Model comparison on the validation period (sorted by PR-AUC)</div>")
            gr.Dataframe(table, interactive=False, wrap=True, show_label=False)
        gr.HTML("<div class='section-title'>Figures from the analysis</div>")
        for row in FIGURE_ROWS:
            row = [(f, c) for f, c in row if (FIG_DIR / f).exists()]
            if not row:
                continue
            with gr.Row(equal_height=True):
                for f, caption in row:
                    with gr.Column():
                        gr.Image(str(FIG_DIR / f), show_label=False, interactive=False,
                                 height=380 if len(row) > 1 else 330)
                        gr.HTML(f"<div class='fig-caption'>{caption}</div>")

    with gr.Tab("About"):
        gr.Markdown(ABOUT)

LAUNCH = dict(theme=THEME, css=CSS, js=FORCE_LIGHT)

if __name__ == "__main__":
    if "PORT" in os.environ:                          # on a hosting service such as Render
        demo.launch(server_name="0.0.0.0", server_port=int(os.environ["PORT"]), **LAUNCH)
    else:                                             # on your computer, or in Colab with a public link
        demo.launch(share="google.colab" in sys.modules, **LAUNCH)