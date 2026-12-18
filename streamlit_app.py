import streamlit as st
import pandas as pd
from pathlib import Path
import numpy as np
from sklearn.preprocessing import MultiLabelBinarizer, normalize
from sklearn.metrics.pairwise import cosine_similarity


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


# Content-based recommendation model

@st.cache_resource
def build_genre_model():

    catalog = load_movie_catalog().reset_index(drop=True)

    # Convert genre strings into lists
    genre_lists = catalog["genres"].fillna(
        "(no genres listed)"
    ).apply(
        lambda genres: (
            [] if genres == "(no genres listed)"
            else genres.split("|")
        )
    )

    # Apply the same genre encoding used in Section 4
    encoder = MultiLabelBinarizer(sparse_output=True)

    genre_matrix = encoder.fit_transform(genre_lists)

    genre_features = normalize(
        genre_matrix,
        norm="l2",
        axis=1
    )

    movie_id_to_row = {
        int(movie_id): row
        for row, movie_id in enumerate(catalog["movieId"])
    }

    return genre_features, movie_id_to_row


def recommend_content_movies_app(movie_id, n=10):

    catalog = load_movie_catalog().reset_index(drop=True)

    genre_features, movie_id_to_row = build_genre_model()

    movie_id = int(movie_id)

    if movie_id not in movie_id_to_row:
        raise ValueError("Movie ID not found.")

    selected_row = movie_id_to_row[movie_id]

    # Calculate cosine similarity against the movie catalog
    similarity_scores = cosine_similarity(
        genre_features[selected_row],
        genre_features
    ).ravel()

    similarity_scores = np.round(
        np.clip(similarity_scores, 0.0, 1.0),
        12
    )

    # Exclude selected movie and movies with no genre overlap
    candidates = catalog.loc[
        (catalog["movieId"] != movie_id)
        & (similarity_scores > 0)
    ].copy()

    candidates["similarity_score"] = (
        similarity_scores[candidates.index]
    )

    # Rank by similarity, rating count and movie ID
    candidates = (
        candidates
        .sort_values(
            ["similarity_score", "rating_count", "movieId"],
            ascending=[False, False, True]
        )
        .head(n)
        .copy()
    )

    candidates["recommendation_source"] = "Genre similarity"

    # Use popularity recommendations if genres are insufficient
    if len(candidates) < n:

        excluded_ids = set(candidates["movieId"]) | {movie_id}

        popularity_rankings = load_popularity_rankings()

        fallback = popularity_rankings.loc[
            ~popularity_rankings["movieId"].isin(excluded_ids)
        ].head(n - len(candidates))[
            ["movieId", "title", "genres", "rating_count"]
        ].copy()

        fallback["similarity_score"] = 0.0
        fallback["recommendation_source"] = "Popularity fallback"

        candidates = pd.concat(
            [candidates, fallback],
            ignore_index=True
        )

    return candidates[
        [
            "movieId",
            "title",
            "genres",
            "rating_count",
            "similarity_score",
            "recommendation_source"
        ]
    ].reset_index(drop=True)


# Display content-based recommendations

if method == "Content-based":

    st.subheader("Top 10 Content-Based Recommendations")

    if selected_movie_id is None:
        st.caption("Select a movie to generate recommendations.")

    elif st.button("Get 10 Recommendations", key="content_button"):

        content_results = recommend_content_movies_app(
            selected_movie_id,
            n=10
        )

        # Validate the recommendation output
        assert len(content_results) == 10
        assert content_results["movieId"].is_unique
        assert selected_movie_id not in set(
            content_results["movieId"]
        )

        results = content_results[
            [
                "title",
                "genres",
                "rating_count",
                "similarity_score",
                "recommendation_source"
            ]
        ].copy()

        results.insert(0, "Rank", range(1, len(results) + 1))

        results = results.rename(columns={
            "title": "Movie",
            "genres": "Genres",
            "rating_count": "Number of Ratings",
            "similarity_score": "Cosine Similarity",
            "recommendation_source": "Recommendation Source"
        })

        st.dataframe(
            results.round(3),
            hide_index=True,
            width="stretch"
        )

        fallback_count = (
            content_results["recommendation_source"]
            .eq("Popularity fallback")
            .sum()
        )

        if fallback_count:
            st.info(
                f"{fallback_count} recommendation(s) used "
                "the popularity fallback."
            )

        st.success("Top 10 recommendations generated successfully.")

