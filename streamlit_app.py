import streamlit as st
import pandas as pd
from pathlib import Path


st.set_page_config(
    page_title="CineVault Movie Recommendation System",
    layout="wide"
)

st.title(" CineVault Movie Recommendation System")

st.write(
    "Discover movies using popularity-based, "
    "content-based and collaborative filtering recommendations."
)


# Recommendation method selection

st.subheader("Choose a Recommendation Method")

method = st.radio(
    "Recommendation method",
    [
        "Popularity-based",
        "Content-based",
        "Collaborative filtering"
    ],
    horizontal=True
)

# Explain the selected recommendation method
method_descriptions = {
    "Popularity-based": (
        "Discover highly rated movies using weighted ratings."
    ),
    "Content-based": (
        "Find movies with similar genres to a selected movie."
    ),
    "Collaborative filtering": (
        "Discover movies based on similarities in user rating patterns."
    )
}

st.info(method_descriptions[method])


# Load the movie catalog
@st.cache_data
def load_movie_catalog():
    catalog_path = (
        Path(__file__).parent / "cinevault_content_catalog.csv"
    )
    return pd.read_csv(catalog_path)


movie_catalog = load_movie_catalog()

# Show movie selection for similarity-based recommenders
if method in ["Content-based", "Collaborative filtering"]:

    st.subheader("Select a Movie")

    # Map each movie ID to its title
    movie_titles = dict(zip(
        movie_catalog["movieId"],
        movie_catalog["title"]
    ))

    selected_movie_id = st.selectbox(
        "Search for a movie",
        options=movie_catalog["movieId"].tolist(),
        format_func=lambda movie_id: (
            f"{movie_titles[movie_id]} (ID: {movie_id})"
        ),
        index=None,
        placeholder="Type a movie title..."
    )

    if selected_movie_id is not None:
        selected_movie = movie_catalog.loc[
            movie_catalog["movieId"] == selected_movie_id
        ].iloc[0]

        st.write("**Selected movie:**", selected_movie["title"])
        st.write("**Genres:**", selected_movie["genres"])

else:
    st.caption(
        "No movie selection is required for popularity-based recommendations."
    )

# Popularity-based recommendations

@st.cache_data
def load_popularity_rankings():
    rankings_path = (
        Path(__file__).parent / "cinevault_popularity_rankings.csv"
    )
    return pd.read_csv(rankings_path)


if method == "Popularity-based":

    st.subheader("Top 10 Popularity-Based Recommendations")

    if st.button("Get 10 Recommendations"):

        popularity_rankings = load_popularity_rankings()

        # Rank using the weighted scores from Section 3
        top10 = (
            popularity_rankings
            .sort_values(
                ["weighted_score", "rating_count", "movieId"],
                ascending=[False, False, True]
            )
            .head(10)
            .copy()
        )

        # Validate the recommendation results
        assert len(top10) == 10
        assert top10["movieId"].is_unique

        # Prepare the results for display
        results = top10[
            [
                "title",
                "genres",
                "rating_count",
                "mean_rating",
                "weighted_score"
            ]
        ].copy()

        results.insert(0, "Rank", range(1, len(results) + 1))

        results = results.rename(columns={
            "title": "Movie",
            "genres": "Genres",
            "rating_count": "Number of Ratings",
            "mean_rating": "Average Rating",
            "weighted_score": "Weighted Score"
        })

        st.dataframe(
            results.round(3),
            hide_index=True,
            width="stretch"
        )

        st.success("Top 10 recommendations generated successfully.")

