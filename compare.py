"""Compare medical checkup places. All sentences are labelled by the same SVM."""
import html
import re
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

APP_DIR = Path(__file__).parent
ORDER = ["negative", "neutral", "positive"]
CHECKUP = r"check[ -]?up|screening|wellness|medical exam|health exam"

st.set_page_config(page_title="Compare checkup places", page_icon="⚖️", layout="wide")


def find(name):
    path = APP_DIR / "data" / name
    return path if path.exists() else APP_DIR / name


def clean(text):
    text = html.unescape(str(text)).replace("<br>", ". ")
    text = re.sub(r"<[^>]+>", " ", text).lower()
    text = re.sub(r"[^a-z0-9'.!?\n ]+", " ", text)
    return re.sub(r"[ \t]+", " ", text).strip()


def sentences(text):
    parts = re.split(r"(?<=[.!?])\s+|\n+", clean(text))
    return [p.strip() for p in parts if len(re.findall(r"[a-z]", p)) >= 3]


@st.cache_data
def load_places():
    return pd.read_csv(find("compare_places.csv"))


@st.cache_resource(show_spinner="Training the SVM...")
def train_svm():
    train = pd.read_csv(find("absa_v3.csv")).drop_duplicates(["review_id", "sentence_id"])
    X = train["sentence"].map(clean)
    models = {}
    for key, column in [("category", "ACD_Aspect_Category"), ("sentiment", "ASC_Sentiment")]:
        models[key] = make_pipeline(
            TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
            LinearSVC(C=0.5, class_weight="balanced"),
        ).fit(X, train[column])
    return models


@st.cache_data(show_spinner="Labelling the uploaded reviews...")
def label_upload(raw, place):
    dates = pd.to_datetime(raw["Review Date"], errors="coerce", utc=True, format="mixed")
    rows = [
        (place, i, date.strftime("%m/%d/%Y"), rating, s)
        for i, (date, rating, review) in enumerate(
            zip(dates, raw["Rating"], raw["Review"].fillna("")), 1)
        if pd.notna(date)
        for s in sentences(review)
    ]
    out = pd.DataFrame(rows, columns=["Place", "review_id", "date", "Rating", "sentence"])
    if not out.empty:
        for key, model in train_svm().items():
            out[key] = model.predict(out["sentence"])
    return out


data = load_places()

# ---------- Add a new place ----------
st.sidebar.header("Add another place")
upload = st.sidebar.file_uploader("Review CSV (Review, Rating, Review Date)", type="csv")
name = st.sidebar.text_input("Place name")
if upload and name:
    raw = pd.read_csv(upload)
    missing = {"Review", "Rating", "Review Date"} - set(raw.columns)
    if missing:
        st.sidebar.error(f"The file is missing: {', '.join(sorted(missing))}")
    else:
        new = label_upload(raw, name.strip())
        if new.empty:
            st.sidebar.error("No reviews with both text and a valid date were found.")
        else:
            data = pd.concat([data[data["Place"] != name.strip()], new], ignore_index=True)

st.title("Compare medical checkup places")
places = sorted(data["Place"].unique())
chosen = st.pills("Click the places to compare", places, selection_mode="multi", default=places)
if len(chosen) < 2:
    st.info("Select at least two places.")
    st.stop()

data["year"] = pd.to_datetime(data["date"], format="%m/%d/%Y").dt.year
view = data[data["Place"].isin(chosen)]
years = sorted(view["year"].unique().tolist())
if len(years) > 1:
    first, last = st.sidebar.select_slider("Review year", years, value=(years[0], years[-1]))
    view = view[view["year"].between(first, last)]
if st.sidebar.checkbox("Only checkup-related reviews"):
    hit = view["sentence"].str.contains(CHECKUP, case=False, na=False)
    keys = pd.MultiIndex.from_frame(view[["Place", "review_id"]])
    view = view[keys.isin(keys[hit])]
if view.empty:
    st.info("No reviews match these filters.")
    st.stop()

reviews = view.drop_duplicates(["Place", "review_id"])
summary = reviews.groupby("Place")["Rating"].agg(reviews="size", average_rating="mean")
share = pd.crosstab(view["Place"], view["sentiment"], normalize="index") * 100
summary = summary.join(share.reindex(columns=ORDER, fill_value=0)).round(2)

tab_over, tab_aspect, tab_trend = st.tabs(["Overview", "Aspects", "Over the years"])

with tab_over:
    st.dataframe(summary)
    st.subheader("Rating comparison")
    fig = px.bar(summary.reset_index(), x="Place", y="average_rating", color="Place",
                 text="average_rating", hover_data=["reviews"], title="Average rating",
                 labels={"average_rating": "Average rating", "Place": ""})
    fig.update_yaxes(range=[0, 5.3])
    st.plotly_chart(fig)

    stars = pd.crosstab(reviews["Place"], reviews["Rating"], normalize="index") * 100
    stars = stars.reindex(columns=[1, 2, 3, 4, 5], fill_value=0)
    by_star = stars.reindex(columns=[1, 2, 3, 4, 5], fill_value=0).reset_index().melt(
        "Place", var_name="Stars", value_name="Percent")
    fig = px.bar(by_star, x="Stars", y="Percent", color="Place", barmode="group",
                 title="Star ratings (% of each place's reviews)")
    st.plotly_chart(fig)

    fig = px.imshow(stars, text_auto=".1f", aspect="auto", color_continuous_scale="Teal",
                    title="Heatmap: star rating (% of each place's reviews)",
                    labels={"x": "Stars", "y": "", "color": "%"})
    st.plotly_chart(fig)
    long = summary[ORDER].reset_index().melt("Place", var_name="Sentiment", value_name="Percent")
    fig = px.bar(long, x="Percent", y="Place", color="Sentiment", orientation="h",
                 title="Sentiment of sentences",
                 color_discrete_map={"positive": "#1B8A5A", "neutral": "#9AA5AB",
                                     "negative": "#C2413B"})
    st.plotly_chart(fig)

with tab_aspect:
    scores = view.groupby(["category", "Place"])["sentiment"].agg(
        net=lambda s: ((s == "positive").mean() - (s == "negative").mean()) * 100,
        mentions="size",
    ).reset_index()
    fig = px.imshow(scores.pivot(index="category", columns="Place", values="net"),
                    text_auto=".0f", aspect="auto", color_continuous_scale="RdYlGn",
                    zmin=-100, zmax=100, title="Heatmap: net score by aspect",
                    labels={"x": "", "y": "", "color": "Net score"})
    st.plotly_chart(fig)
    fig = px.bar(scores, x="category", y="net", color="Place", barmode="group",
                 hover_data=["mentions"], labels={"category": "", "net": "Net score"})
    st.plotly_chart(fig)
    st.caption("Net score = % positive minus % negative. Check mentions before comparing.")

with tab_trend:
    yearly = reviews.groupby(["year", "Place"])["Rating"].agg(rating="mean", reviews="size").reset_index()
    fig = px.line(yearly, x="year", y="rating", color="Place", markers=True,
                  hover_data=["reviews"], title="Average rating by year")
    fig.update_xaxes(dtick=1)
    st.plotly_chart(fig)

st.caption("Categories and sentiments are SVM predictions learned from LifeCare review labels.")
