import streamlit as st
from backend import get_movie_titles, recommend_movies

st.set_page_config(page_title="Movie Recommender System", page_icon="🎬")
st.title("Movie Recommender System")
st.write("Select a movie to discover five similar movies.")

try:
    movie_titles = get_movie_titles()
    if not movie_titles:
        st.error("No movie titles were found in the TMDB dataset.")
    else:
        selected_movie = st.selectbox("Select Movie:", movie_titles)
        if st.button("Recommend", type="primary"):
            with st.spinner("Finding similar movies..."):
                recommendations = recommend_movies(selected_movie)
            if recommendations:
                st.subheader("Recommended Movies")
                for number, title in enumerate(recommendations, start=1):
                    st.write(f"{number}. {title}")
            else:
                st.warning("No recommendations were found for this movie.")
except FileNotFoundError as error:
    st.error("The movie.pkl and similarity.pkl model files must be in the project root.")
    st.caption(str(error))
except Exception as error:
    st.error("The recommendation system could not be initialized.")
    st.exception(error)
