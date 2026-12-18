import streamlit as st
import pandas as pd
from pathlib import Path
import numpy as np
from sklearn.preprocessing import MultiLabelBinarizer, normalize
from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse import load_npz
import re


# Format MovieLens titles for display and searching

def format_movie_title(title):
    match = re.fullmatch(
        r"^(.*), (The|An|A)(?= \(|$)(.*)$",
        title
    )

    if match:
        movie_name, article, suffix = match.groups()
        return f"{article} {movie_name}{suffix}"

    return title


# Format genres for display without changing the original data
def format_genres(genres):
    if pd.isna(genres) or genres == "(no genres listed)":
        return "Not specified"

    return ", ".join(genres.split("|"))


# Explain the recommendation results to users
def show_recommendation_reasons(recommendations, method, selected_movie=None):

    with st.expander("Why were these movies recommended?"):

        if method == "Popularity-based":
            st.caption(
                "Weighted ratings balance average user ratings "
                "with the number of ratings a movie received."
            )
        else:
            st.caption(
                "Similarity measures relationships between movies, "
                "not the probability that you will enjoy them."
            )

        selected_genres = set()

        if selected_movie is not None:
            genres = selected_movie["genres"]

            if pd.notna(genres) and genres != "(no genres listed)":
                selected_genres = set(genres.split("|"))

        for _, movie in recommendations.head(5).iterrows():

            title = format_movie_title(movie["title"])

            if method == "Popularity-based":
                reason = (
                    f"Average rating: {movie['mean_rating']:.3f}/5 "
                    f"from {int(movie['rating_count'])} ratings. "
                    f"Weighted score: {movie['weighted_score']:.3f}."
                )

            elif movie["recommendation_source"] == "Rating similarity":
                reason = (
                    f"Similar audience rating patterns. "
                    f"Cosine similarity: {movie['rating_similarity']:.3f}. "
                    f"Shared raters: {int(movie['shared_raters'])}."
                )

            elif movie["recommendation_source"] in [
                "Genre similarity", "Genre fallback"
            ]:
                movie_genres = set(str(movie["genres"]).split("|"))
                shared_genres = sorted(selected_genres & movie_genres)

                reason = (
                    "Shared genres: " + ", ".join(shared_genres) + "."
                )

                if movie["recommendation_source"] == "Genre fallback":
                    reason += (
                        " Used because collaborative rating "
                        "evidence was insufficient."
                    )

            else:
                reason = (
                    "Recommended through weighted popularity rankings "
                    "because similarity evidence was insufficient."
                )

            st.markdown(f"**{title}**: {reason}")

        st.caption("Showing explanations for the top five recommendations.")



st.set_page_config(
    page_title="CineVault Movie Recommendation System",
    layout="wide"
)

st.title(" CineVault Movie Recommendation System")

st.write(
    "Discover movies using popularity-based, "
    "content-based and collaborative filtering recommendations."
)


# Developer attribution and project source
st.caption(
    "Developed by **Samuel Edozie** | "
    "[GitHub Profile](https://github.com/SamuelEdozie) | "
    "[Project Repository](https://github.com/SamuelEdozie/CineVault-Movie-Recommendation-System)"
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

st.caption(method_descriptions[method])


# Load the movie catalog
@st.cache_data
def load_movie_catalog():
    catalog_path = (
        Path(__file__).parent / "cinevault_content_catalog.csv"
    )
    return pd.read_csv(catalog_path)


movie_catalog = load_movie_catalog()


# Create user-friendly titles without modifying the original data
movie_catalog["display_title"] = (
    movie_catalog["title"].apply(format_movie_title)
)


# Show movie selection for similarity-based recommenders
if method in ["Content-based", "Collaborative filtering"]:

    st.subheader("Select a Movie")

    # Map movie IDs to user-friendly titles
    movie_titles = dict(zip(
        movie_catalog["movieId"],
        movie_catalog["display_title"]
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

        st.write("**Selected movie:**", selected_movie["display_title"])
        st.write("**Genres:**", format_genres(selected_movie["genres"]))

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

        results["title"] = results["title"].apply(format_movie_title)
        results["genres"] = results["genres"].apply(format_genres)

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
            width="stretch",
            column_config={
                "Average Rating": st.column_config.NumberColumn(
                    "Average Rating", format="%.3f"
                ),
                "Weighted Score": st.column_config.NumberColumn(
                    "Weighted Score", format="%.3f"
                )
            }
        )
        # Display recommendation explanations below the table
        show_recommendation_reasons(top10, "Popularity-based")
        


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

        results["title"] = results["title"].apply(format_movie_title)
        results["genres"] = results["genres"].apply(format_genres)

        # Format content-based similarity scores for display
        results["similarity_score"] = [
            f"{score:.3f}" if source == "Genre similarity" else "N/A"
            for score, source in zip(
                results["similarity_score"],
                results["recommendation_source"]
            )
        ]

        results.insert(0, "Rank", range(1, len(results) + 1))

        results = results.rename(columns={
            "title": "Movie",
            "genres": "Genres",
            "rating_count": "Number of Ratings",
            "similarity_score": "Cosine Similarity",
            "recommendation_source": "Recommendation Source"
        })

        st.dataframe(
            results,
            hide_index=True,
            width="stretch"
        )
          
        # Display recommendation explanations below the table
        show_recommendation_reasons(
            content_results, "Content-based", selected_movie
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

        


# Load the collaborative filtering model from Section 5

@st.cache_resource
def load_collaborative_model():

    data_dir = Path(__file__).parent

    centered_matrix = load_npz(
        data_dir / "cinevault_collab_centered.npz"
    ).tocsr()

    presence_matrix = load_npz(
        data_dir / "cinevault_collab_presence.npz"
    ).tocsr()

    movie_ids = pd.read_csv(
        data_dir / "cinevault_collab_movie_ids.csv"
    )["movieId"].tolist()

    catalog = load_movie_catalog().reset_index(drop=True)

    # Ensure movie rows match the original Colab model
    assert movie_ids == catalog["movieId"].tolist(), (
        "Collaborative movie IDs do not match the catalog."
    )

    assert centered_matrix.shape == presence_matrix.shape
    assert centered_matrix.shape[0] == len(movie_ids)

    movie_id_to_row = {
        int(movie_id): row
        for row, movie_id in enumerate(movie_ids)
    }

    return centered_matrix, presence_matrix, movie_id_to_row


# Item-based collaborative filtering recommendations

def recommend_collaborative_movies_app(
    movie_id, n=10, min_shared_users=5, min_candidate_ratings=20
):

    catalog = load_movie_catalog().reset_index(drop=True)

    centered_matrix, presence_matrix, movie_id_to_row = (
        load_collaborative_model()
    )

    movie_id = int(movie_id)

    if movie_id not in movie_id_to_row:
        raise ValueError("Movie ID not found.")

    if not 1 <= n < len(catalog):
        raise ValueError("Invalid recommendation count.")

    selected_row = movie_id_to_row[movie_id]

    # Calculate cosine similarity from user-centred ratings
    similarity_scores = cosine_similarity(
        centered_matrix.getrow(selected_row),
        centered_matrix
    ).ravel()

    # Count the number of users who rated both movies
    shared_users = (
        presence_matrix
        @ presence_matrix.getrow(selected_row).T
    ).toarray().ravel().astype(int)

    # Apply the same evidence thresholds as Section 5
    eligible = (
        (catalog["movieId"].to_numpy() != movie_id)
        & (
            catalog["rating_count"].to_numpy()
            >= min_candidate_ratings
        )
        & (shared_users >= min_shared_users)
        & (similarity_scores > 0)
    )

    candidates = catalog.loc[eligible].copy()

    candidates["rating_similarity"] = similarity_scores[eligible]
    candidates["genre_similarity"] = np.nan
    candidates["shared_raters"] = shared_users[eligible]
    candidates["recommendation_source"] = "Rating similarity"

    candidates = (
        candidates.sort_values(
            [
                "rating_similarity",
                "shared_raters",
                "rating_count",
                "movieId"
            ],
            ascending=[False, False, False, True]
        )
        .head(n)
        .copy()
    )

    # Fall back to genre recommendations when necessary
    if len(candidates) < n:

        backup_n = min(
            len(catalog) - 1,
            max(n * 4, 40)
        )

        backup = recommend_content_movies_app(
            movie_id, n=backup_n
        )

        backup = backup.loc[
            ~backup["movieId"].isin(candidates["movieId"])
        ].head(n - len(candidates)).copy()

        backup["rating_similarity"] = np.nan
        backup["genre_similarity"] = backup["similarity_score"]
        backup["shared_raters"] = 0

        backup["recommendation_source"] = (
            backup["recommendation_source"].replace({
                "Genre similarity": "Genre fallback"
            })
        )

        candidates = pd.concat(
            [candidates, backup],
            ignore_index=True
        )

    # Use popularity recommendations if still needed
    if len(candidates) < n:

        excluded_ids = set(candidates["movieId"]) | {movie_id}

        extra = load_popularity_rankings().loc[
            lambda df: ~df["movieId"].isin(excluded_ids)
        ].head(n - len(candidates)).copy()

        extra["rating_similarity"] = np.nan
        extra["genre_similarity"] = np.nan
        extra["shared_raters"] = 0
        extra["recommendation_source"] = "Popularity fallback"

        candidates = pd.concat(
            [candidates, extra],
            ignore_index=True
        )

    return candidates[
        [
            "movieId",
            "title",
            "genres",
            "rating_count",
            "rating_similarity",
            "genre_similarity",
            "shared_raters",
            "recommendation_source"
        ]
    ].head(n).reset_index(drop=True)


# Display collaborative filtering recommendations

if method == "Collaborative filtering":

    st.subheader("Top 10 Collaborative Filtering Recommendations")

    if selected_movie_id is None:
        st.caption("Select a movie to generate recommendations.")

    elif st.button("Get 10 Recommendations", key="collab_button"):

        collab_results = recommend_collaborative_movies_app(
            selected_movie_id,
            n=10
        )

        # Validate the recommendation output
        assert len(collab_results) == 10
        assert collab_results["movieId"].is_unique
        assert selected_movie_id not in set(
            collab_results["movieId"]
        )

        results = collab_results[
            [
                "title",
                "genres",
                "rating_count",
                "rating_similarity",
                "genre_similarity",
                "shared_raters",
                "recommendation_source"
            ]
        ].copy()

        results["title"] = results["title"].apply(format_movie_title)
        results["genres"] = results["genres"].apply(format_genres)
        
        # Format similarity scores only in the display copy
        for score_column in ["rating_similarity", "genre_similarity"]:
            results[score_column] = results[score_column].map(
                lambda score: f"{score:.3f}" if pd.notna(score) else "N/A"
            )

        # Shared raters are only relevant to rating-based results
        results["shared_raters"] = [
            str(int(count)) if source == "Rating similarity" else "Not used"
            for count, source in zip(
                results["shared_raters"],
                results["recommendation_source"]
            )
        ]
        
        results.insert(0, "Rank", range(1, len(results) + 1))

        results = results.rename(columns={
            "title": "Movie",
            "genres": "Genres",
            "rating_count": "Number of Ratings",
            "rating_similarity": "Rating Similarity",
            "genre_similarity": "Genre Similarity",
            "shared_raters": "Shared Raters",
            "recommendation_source": "Recommendation Source"
        })

        st.dataframe(
            results,
            hide_index=True,
            width="stretch"
        )

        # Display recommendation explanations below the table
        show_recommendation_reasons(
            collab_results, "Collaborative filtering", selected_movie
        )

        fallback_count = (
            collab_results["recommendation_source"]
            .str.contains("fallback", case=False, na=False)
            .sum()
        )

        if fallback_count:
            st.info(
                f"{fallback_count} recommendation(s) used "
                "a fallback because rating evidence was limited."
            )

        

