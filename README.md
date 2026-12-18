
# CineVault Movie Recommendation System

An interactive movie recommendation application developed as part of the 10Alytics Machine Learning Capstone Project.

CineVault helps users discover movies through three recommendation approaches: popularity-based recommendations, content-based filtering and item-based collaborative filtering.

**Live Application:** https://cinevault-movie-recommender.streamlit.app/

**Developer:** [Samuel Edozie](https://github.com/SamuelEdozie)

## Project Overview

Movie recommendation systems help streaming platforms improve content discovery by identifying relevant movies from a large catalogue.

CineVault demonstrates how three recommendation methods can address different situations:

- **Popularity-based recommendations:** Suggest well-rated movies to new users without requiring a selected film.
- **Content-based filtering:** Recommend movies with similar genre characteristics.
- **Collaborative filtering:** Recommend movies based on similarities in users' rating patterns.

The application also provides fallback recommendations when insufficient information is available.

## Dataset

The project uses the MovieLens `ml-latest-small` dataset, provided by GroupLens Research at the University of Minnesota.

| Dataset Statistic | Value |
|---|---|
| Movies | 9,742 |
| Ratings | 100,836 |
| Users | 610 |
| Tag applications | 3,683 |

The analysis uses three source datasets:

- `movies.csv`: Movie titles, identifiers and genres.
- `ratings.csv`: User ratings and timestamps.
- `tags.csv`: User-generated movie tags.

Dataset: https://grouplens.org/datasets/movielens/

## Project Methodology

### Data Preparation and Cleaning

The initial datasets were inspected for missing values, duplicate records and key inconsistencies. Movie release years and genres were extracted, timestamps were processed, and ratings were joined with movie information.

### Exploratory Data Analysis

The analysis examined:

- Distribution of movie ratings.
- Most-rated and highest-rated movies.
- Rating activity across users and movies.
- Common genres and average ratings by genre.
- Long-tail behaviour within the movie catalogue.

### Popularity-Based Recommendation System

A weighted rating formula balances a movie's average rating with the number of ratings it received.

This reduces the risk of ranking movies highly based on only a few positive ratings.

The model produces 10 recommendations without requiring users to select a movie.

### Content-Based Recommendation System

Movies are represented using their genre information.

Cosine similarity measures the relationship between movie genre vectors, allowing the system to recommend films with similar genre characteristics.

When suitable genre information is unavailable, the application uses popularity-based fallback recommendations.

### Collaborative Filtering Recommendation System

Item-based collaborative filtering uses historical user ratings to identify movies with similar audience-rating patterns.

The application uses a sparse user-movie rating representation and cosine similarity to generate recommendations.

When collaborative rating evidence is insufficient, genre-based recommendations provide a fallback.

## Example Recommendation Results

| Method | Selected Movie | Top Recommendation |
|---|---|---|
| Popularity-based | None required | The Shawshank Redemption (1994) |
| Content-based | Toy Story (1995) | Monsters, Inc. (2001) |
| Collaborative filtering | Jumanji (1995) | Mrs. Doubtfire (1993) |

In the tested application:

- The Shawshank Redemption achieved a weighted score of **4.403**.
- Monsters, Inc. achieved a genre cosine similarity of **1.000** with Toy Story.
- Mrs. Doubtfire achieved a collaborative rating similarity of **0.230** with Jumanji.

These scores describe the respective ranking or similarity methods. They are not probabilities that a user will enjoy a movie.


## Application Screenshots

### Popularity-Based Recommendations

![CineVault popularity-based recommendations](screenshots/popularity-based.png)

### Content-Based Recommendations

![CineVault content-based recommendations](screenshots/content-based.png)

### Collaborative Filtering Recommendations

![CineVault collaborative filtering recommendations](screenshots/collaborative-filtering.png)


## Streamlit Application Features

- Three selectable recommendation methods.
- Searchable movie catalogue.
- Top 10 recommendations.
- Movie titles and genres displayed in a readable format.
- Weighted rating and similarity scores.
- Shared-rater information for collaborative recommendations.
- Fallback recommendations for limited movie information.
- Expandable explanations describing why movies were recommended.

## Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- SciPy
- Matplotlib
- Google Colab
- Streamlit
- GitHub and GitHub Codespaces

## Running the Application Locally

Clone the repository:

```bash
git clone https://github.com/SamuelEdozie/CineVault-Movie-Recommendation-System.git
cd CineVault-Movie-Recommendation-System
```

Install the project dependencies using `uv`:

```bash
uv sync
```

Launch the Streamlit application:

```bash
uv run streamlit run streamlit_app.py
```

The application uses the included CSV and NPZ model exports for recommendations.

## Project Structure

The repository contains:

- `streamlit_app.py`: Interactive Streamlit application.
- The project notebook (`.ipynb`): Data cleaning, exploratory analysis, recommendation development and model comparison.
- `cinevault_content_catalog.csv`: Prepared movie catalogue.
- `cinevault_popularity_rankings.csv`: Popularity-based rankings.
- `cinevault_collab_movie_ids.csv`: Movie identifiers used by collaborative filtering.
- `cinevault_collab_centered.npz`: Sparse collaborative rating representation.
- `cinevault_collab_presence.npz`: Sparse rating-presence representation.
- `pyproject.toml` and `uv.lock`: Python dependencies.
- `README.md`: Project documentation.

The original MovieLens datasets can be obtained from GroupLens.

## Limitations

- Genre-based similarity does not understand plot, themes or movie franchises beyond the provided genre labels.
- Collaborative filtering is less reliable when movies have limited rating histories.
- Popularity-based recommendations are not personalised.
- The MovieLens dataset represents historical user ratings rather than current streaming behaviour.
- A similarity score indicates a relationship between movies, not guaranteed viewer satisfaction.

## Future Improvements

Potential extensions include:

- More detailed movie descriptions and metadata.
- User-specific recommendation profiles.
- Hybrid recommendation methods.
- Movie posters and richer visual presentation.
- Evaluation using additional recommendation-quality metrics.

## Data Attribution

This project uses the MovieLens dataset provided by GroupLens Research.

Harper, F. M., & Konstan, J. A. (2015). *The MovieLens Datasets: History and Context*. ACM Transactions on Interactive Intelligent Systems, 5(4), Article 19.

https://doi.org/10.1145/2827872

MovieLens data is subject to its own usage conditions. Its inclusion does not imply endorsement from GroupLens or the University of Minnesota.

## Developer

**Samuel Edozie**

- GitHub: https://github.com/SamuelEdozie
- Live Application: https://cinevault-movie-recommender.streamlit.app/

Developed as part of the 10Alytics Machine Learning Capstone Project.
