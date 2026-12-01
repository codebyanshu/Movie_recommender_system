import ast
from pathlib import Path

import pandas as pd
import streamlit as st
from nltk.stem.porter import PorterStemmer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

_PROJECT_DIR = Path(__file__).resolve().parent


@st.cache_resource(show_spinner="Preparing movie recommendation model...")
def load_recommender():
    movies = pd.read_csv(_PROJECT_DIR / "tmdb_5000_movies.csv")
    credits = pd.read_csv(_PROJECT_DIR / "tmdb_5000_credits.csv")

    # Preserve the merge and preprocessing used in main.ipynb.
    movies = movies.merge(credits, on="title")
    movies = movies[["genres", "movie_id", "keywords", "title",
                     "overview", "cast", "crew"]]
    movies.dropna(inplace=True)

    def convert_to_list(value):
        return [item["name"] for item in ast.literal_eval(value)]

    def convert_to_actor_list(value):
        actors = []
        for item in ast.literal_eval(value):
            if len(actors) == 3:
                break
            actors.append(item["name"])
        return actors

    def fetch_director(value):
        for item in ast.literal_eval(value):
            if item["job"] == "Director":
                return [item["name"]]
        return []

    movies["genres"] = movies["genres"].apply(convert_to_list)
    movies["keywords"] = movies["keywords"].apply(convert_to_list)
    movies["cast"] = movies["cast"].apply(convert_to_actor_list)
    movies["crew"] = movies["crew"].apply(fetch_director)
    movies["overview"] = movies["overview"].apply(lambda value: value.split())

    for column in ["keywords", "genres", "cast", "crew"]:
        movies[column] = movies[column].apply(
            lambda items: [item.replace(" ", "") for item in items]
        )

    movies["tags"] = (movies["genres"] + movies["keywords"]
                      + movies["overview"] + movies["cast"] + movies["crew"])

    new_df = movies[["movie_id", "title", "tags"]].copy()
    new_df["tags"] = new_df["tags"].apply(lambda items: " ".join(items))
    new_df["tags"] = new_df["tags"].str.lower()

    stemmer = PorterStemmer()

    def stem(text):
        return " ".join(stemmer.stem(word) for word in text.split())

    new_df["tags"] = new_df["tags"].apply(stem)

    cv = CountVectorizer(max_features=1000, stop_words="english")
    vectors = cv.fit_transform(new_df["tags"])  # Keep sparse; never call toarray().

    return new_df.reset_index(drop=True), vectors


def get_movie_titles():
    new_df, _ = load_recommender()
    return new_df["title"].drop_duplicates().sort_values().tolist()


def recommend_movies(movie_title, number_of_recommendations=5):
    new_df, vectors = load_recommender()
    matches = new_df.index[new_df["title"] == movie_title].tolist()
    if not matches:
        return []

    movie_index = matches[0]
    distances = cosine_similarity(vectors[movie_index], vectors).flatten()
    ranked_indices = distances.argsort()[::-1]

    recommendations = []
    for index in ranked_indices:
        if index == movie_index:
            continue
        recommendations.append(new_df.iloc[index]["title"])
        if len(recommendations) == number_of_recommendations:
            break
    return recommendations
