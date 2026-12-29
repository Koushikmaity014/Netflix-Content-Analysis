# Netflix Content Analysis

Exploratory Data Analysis of Netflix Movies and TV Shows using Python, Pandas and Plotly — now with an interactive Streamlit dashboard on top.

**🚀 Live dashboard:** https://netflix-content-analysis-koushik.streamlit.app/

---

## Overview

This project performs an Exploratory Data Analysis (EDA) on a detailed Netflix Movies and TV Shows dataset. The objective is to clean the data, engineer useful features, visualize important trends, and derive meaningful insights regarding Netflix's content library.

The analysis itself lives in `Netflix-Content-Analysis.ipynb`. On top of it, `app.py` turns the same cleaning/feature-engineering pipeline into a filterable, interactive Streamlit dashboard so the insights can be explored without running the notebook.

## Objectives

- Perform data cleaning and preprocessing
- Handle missing values
- Engineer meaningful features
- Analyze genres, countries and languages
- Explore audience ratings and popularity
- Visualize trends using Plotly

## Dataset

| | Count |
|---|---|
| Movies | 16,000 |
| TV Shows | 16,000 |
| **Total** | **32,000 titles** |

## Workflow

Project Overview → Data Cleaning → Feature Engineering → Dataset Limitations → Exploratory Data Analysis → Conclusion

## Key Insights

- Drama is the most common genre.
- English is the dominant language.
- The United States contributes the highest number of titles.
- Popularity is more closely related to audience engagement (vote count) than average rating.
- Netflix hosts content from numerous countries, reflecting its global reach.

## Technologies

- Python
- Pandas / NumPy
- Plotly
- Matplotlib / Seaborn
- Streamlit
- Google Colab

---

## Streamlit Dashboard

**Live app:** https://netflix-content-analysis.streamlit.app/

### Run it locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

The two CSV files should sit in a `data/` folder next to `app.py` (already included here), or you can upload your own copies from the sidebar.

### What's inside

- **Sidebar filters** — content type, release year range, genre, country, language, rating range.
- **Overview** — movie/TV split, missing-value chart, content added by month/year, release year distribution.
- **Genres** — top movie/TV genres, side-by-side comparison, genre-count distribution.
- **Country & Language** — top producing countries (bar + world map), top languages by content type.
- **Ratings & Popularity** — rating/popularity distributions, rating vs. popularity scatter, popularity over time, popularity vs. vote count, correlation heatmap, top 20 titles table.
- **Directors & Cast** — top directors/actors by title count, cast-size distribution.
- **Title Explorer** — searchable, sortable table with CSV export.
- **About the Data** — cleaning steps, engineered features, and known dataset limitations (including the fixed-2000-titles-per-year sampling caveat).

All charts respect the active sidebar filters.

### Data cleaning & feature engineering (mirrors the notebook)

- Dropped `budget` / `revenue` (movies-only) before combining datasets.
- Dropped `duration` (missing for all movie rows).
- Filled missing `director`, `cast`, `country`, `description`, `genres` with `"No Data"`.
- Split compound genre labels (*Action & Adventure*, *Sci-Fi & Fantasy*, *War & Politics*) into their component genres.
- Recoded stray `"Unknown"` genre entries to `"Romance"` (manually verified in the source notebook).
- Engineered `month_added`, `year_added` (parsed from `date_added`), plus `genre_count`, `director_count`, `cast_count`.

### Known limitations

- The dataset uses a **fixed sampling of ~2,000 titles per year**, so it is *not* representative of Netflix's actual year-over-year content growth.
- `duration` is unusable across the combined dataset (missing for all movies).
- `popularity`, `vote_count`, and `vote_average` are a **snapshot in time**, not live metrics.
- Several fields (director, cast, country, genres) contain multiple comma-separated values per row and were split/exploded for frequency-based charts.
