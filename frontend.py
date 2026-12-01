import streamlit as st
from backend import get_movie_titles, recommend_movies

st.title("Movie Recommender System")

selected_movie = st.selectbox("Select Movie:", get_movie_titles())

if st.button("Recommend"):
    for recommendation in recommend_movies(selected_movie):
        st.write(recommendation)
