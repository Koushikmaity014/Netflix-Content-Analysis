import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

# --------------------------------------------------------------------------------------
# Page config
# --------------------------------------------------------------------------------------
st.set_page_config(
    page_title="Netflix Content Analysis",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

PLOT_STYLE = dict(title_x=0.5, height=520, template="plotly_dark")
NETFLIX_RED = "#E50914"
VIBRANT_TEAL = "#00E0C6"
VIBRANT_GOLD = "#FFC300"
VIBRANT_PURPLE = "#B983FF"
COLOR_SEQ = px.colors.sequential.Reds_r


# --------------------------------------------------------------------------------------
# Data loading & cleaning (mirrors the notebook's cleaning / feature engineering steps)
# --------------------------------------------------------------------------------------
@st.cache_data(show_spinner="Loading and cleaning Netflix data...")
def load_data(movies_path: str, tv_path: str) -> pd.DataFrame:
    movies = pd.read_csv(movies_path)
    tv = pd.read_csv(tv_path)

    for col in ("budget", "revenue"):
        if col in movies.columns:
            movies = movies.drop(columns=[col])

    netflix = pd.concat([movies, tv], axis=0, ignore_index=True)
    if "duration" in netflix.columns:
        netflix = netflix.drop(columns=["duration"])

    for col in ["director", "cast", "country", "description", "genres"]:
        netflix[col] = netflix[col].fillna("No Data")


    netflix["genres"] = netflix["genres"].str.strip()
    combo_map = {
        "Action & Adventure": "Adventure",
        "Sci-Fi & Fantasy": "Science Fiction",
        "War & Politics": "War",
    }
    for combo, extra in combo_map.items():
        mask = netflix["genres"].str.contains(combo, regex=False)
        netflix.loc[mask, "genres"] = netflix.loc[mask, "genres"] + f", {extra}"
        netflix["genres"] = netflix["genres"].str.replace(combo, "", regex=False)

    unk_mask = netflix["genres"].str.contains("Unknown", regex=False)
    netflix.loc[unk_mask, "genres"] = netflix.loc[unk_mask, "genres"].str.replace( "Unknown", "Romance", regex=False)
    netflix["genres"] = (
        netflix["genres"]
        .str.replace(r"\s*,\s*", ", ", regex=True)
        .str.strip(", ")
    )

    # feature engineering
    netflix["date_added"] = pd.to_datetime(netflix["date_added"], errors="coerce")
    netflix.insert(7, "month_added", netflix["date_added"].dt.month_name())
    netflix.insert(8, "year_added", netflix["date_added"].dt.year)
    netflix["cast_count"] = netflix["cast"].str.split(",").apply(len)
    netflix["genre_count"] = netflix["genres"].str.split(",").apply(len)
    netflix["director_count"] = netflix["director"].str.split(",").apply(len)
    netflix.loc[netflix["cast"] == "No Data", "cast_count"] = 0
    netflix.loc[netflix["genres"] == "No Data", "genre_count"] = 0
    netflix.loc[netflix["director"] == "No Data", "director_count"] = 0

    return netflix


@st.cache_data
def explode_col(df: pd.DataFrame, col: str, exclude_no_data: bool = True) -> pd.Series:
    data = df[df[col] != "No Data"] if exclude_no_data else df
    return data[col].str.split(",").explode().str.strip()


MONTH_ORDER = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "Data"

df_raw = load_data(
    DATA_DIR / "netflix_movies_detailed_up_to_2025.csv",
    DATA_DIR / "netflix_tv_shows_detailed_up_to_2025.csv"
)

# --------------------------------------------------------------------------------------
# Sidebar -filters
# --------------------------------------------------------------------------------------

st.sidebar.title("🎬 Netflix Content Analysis")
st.sidebar.caption("Exploratory Data Analysis Dashboard")
st.sidebar.divider()
st.sidebar.subheader("🔎 Filters")

if "filter_version" not in st.session_state:
    st.session_state["filter_version"] = 0
fv = st.session_state["filter_version"]

content_type = st.sidebar.multiselect("Content type", options=sorted(df_raw["type"].unique()), default=list(df_raw["type"].unique()),key=f"f_type{fv}")

year_min, year_max = int(df_raw["release_year"].min()), int(df_raw["release_year"].max())
release_year_range = st.sidebar.slider("Release year", min_value=year_min, max_value=year_max, value=(year_min, year_max),key=f"f_year{fv}")

all_genres = sorted(explode_col(df_raw, "genres").unique())
genre_filter = st.sidebar.multiselect("Genre", options=all_genres, default=[],key=f"f_genre{fv}")

all_countries = sorted(explode_col(df_raw, "country").unique())
country_filter = st.sidebar.multiselect("Country", options=all_countries, default=[],key=f"f_country{fv}")

all_languages = sorted(df_raw["language"].dropna().unique())
language_filter = st.sidebar.multiselect("Language", options=all_languages, default=[],key=f"f_language{fv}")

rating_min, rating_max = float(df_raw["vote_average"].min()), float(df_raw["vote_average"].max())
rating_range = st.sidebar.slider(
    "Audience rating (vote_average)",
    min_value=round(rating_min, 1),
    max_value=round(rating_max, 1),
    value=(round(rating_min, 1), round(rating_max, 1)),
    key=f"f_rating{fv}")

st.sidebar.divider()

if st.sidebar.button("♻️ Reset filters"):
    st.session_state["filter_version"] += 1
    st.rerun()

# --------------------------------------------------------------------------------------
# Apply filters
# --------------------------------------------------------------------------------------
df = df_raw[
    df_raw["type"].isin(content_type)
    & df_raw["release_year"].between(*release_year_range)
    & df_raw["vote_average"].between(*rating_range)
].copy()

if genre_filter:
    df = df[df["genres"].apply(lambda g: any(genre in g for genre in genre_filter))]
if country_filter:
    df = df[df["country"].apply(lambda c: any(country in c for country in country_filter))]
if language_filter:
    df = df[df["language"].isin(language_filter)]

if df.empty:
    st.warning("No titles match the current filters. Try widening your selection.")
    st.stop()

# --------------------------------------------------------------------------------------
# Header + KPIs
# --------------------------------------------------------------------------------------
st.title("🎬 Netflix Content Analysis")
st.caption(
    "Exploratory Data Analysis of Netflix Movies and TV Shows — "
    f"showing **{len(df):,}** of **{len(df_raw):,}** titles based on current filters."
)

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Total Titles", f"{len(df):,}")
k2.metric("Movies", f"{(df['type'] == 'Movie').sum():,}")
k3.metric("TV Shows", f"{(df['type'] == 'TV Show').sum():,}")
k4.metric("Avg. Rating", f"{df['vote_average'].mean():.2f}")
k5.metric("Avg. Popularity", f"{df['popularity'].mean():.1f}")

st.divider()

# --------------------------------------------------------------------------------------
# Tabs
# --------------------------------------------------------------------------------------
tab_overview, tab_genre, tab_geo, tab_rating, tab_people, tab_explorer, tab_about = st.tabs(
    [
        "📊 Overview",
        "🎭 Genres",
        "🌍 Country & Language",
        "⭐ Ratings & Popularity",
        "🎥 Directors & Cast",
        "🔍 Title Explorer",
        "ℹ️ About the Data",
    ]
)

# ---------------------------- OVERVIEW ----------------------------
with tab_overview:

    type_counts = df["type"].value_counts()
    fig = px.pie(
        names=type_counts.index,
        values=type_counts.values,
        title="Movies vs TV Shows",
        hole=0.25,
        color_discrete_sequence=[NETFLIX_RED, "#B3B3B3"],
    )
    fig.update_layout(**PLOT_STYLE)
    st.plotly_chart(fig, width='stretch')

    c3, c4 = st.columns(2)
    with c3:
        month_counts = (df.groupby(["month_added", "type"]).size().reset_index(name="Titles"))
        month_counts["month_added"] = pd.Categorical(month_counts["month_added"], categories=MONTH_ORDER, ordered=True)
        month_counts = month_counts.sort_values("month_added")

        fig = px.bar(
            month_counts,x="month_added", y="Titles", title="Content Added by Month",color="type",barmode="stack",
            labels={"month_added": "Month", "type": "Type"},
            color_discrete_sequence=[NETFLIX_RED, "#B3B3B3"],
        )
        fig.update_layout(**PLOT_STYLE, coloraxis_showscale=False)
        st.plotly_chart(fig, width='stretch')

    with c4:
        year_added_counts = (df.groupby(["year_added", "type"]).size().reset_index(name="Titles"))
        fig = px.line(
            year_added_counts,x="year_added", y="Titles",color="type", markers=True,
            title="Titles Added by Year",
            labels={"x": "Year Added", "y": "Titles"},
            color_discrete_sequence=[NETFLIX_RED, "#B3B3B3"],
        )
        
        fig.update_layout(**PLOT_STYLE)
        st.plotly_chart(fig, width='stretch')
        st.caption(
            "⚠️ This dataset samples a fixed number of titles per year, so this chart "
            "does not reflect Netflix's true content-growth trend."
        )

    fig = px.histogram(
        df, x="release_year", color="type", nbins=40, barmode="overlay",
        title="Titles by Release Year",
        color_discrete_sequence=[NETFLIX_RED, "#B3B3B3"],
    )
    fig.update_layout(**PLOT_STYLE)
    st.plotly_chart(fig, width='stretch')

# ---------------------------- GENRES ----------------------------
with tab_genre:
    movie_genres = explode_col(df[df["type"] == "Movie"], "genres").value_counts()
    tv_genres = explode_col(df[df["type"] == "TV Show"], "genres").value_counts()

    n = st.slider("Number of top genres to show", 5, 25, 15, key="genre_n")

    c1, c2 = st.columns(2)
    with c1:
        if len(movie_genres):
            fig = px.bar(
                movie_genres.head(n), orientation="h",
                title=f"Top {n} Movie Genres",
                labels={"value": "Titles", "index": "Genre"},
                color_discrete_sequence=[NETFLIX_RED],
            )
            fig.update_layout(**PLOT_STYLE, yaxis=dict(autorange="reversed"),
                               showlegend=False, coloraxis_showscale=False)
            st.plotly_chart(fig, width='stretch')
        else:
            st.info("No movies match the current filters.")

    with c2:
        if len(tv_genres):
            fig = px.bar(
                tv_genres.head(n), orientation="h",
                title=f"Top {n} TV Show Genres",
                labels={"value": "Titles", "index": "Genre"},
                color_discrete_sequence=[VIBRANT_TEAL],
            )
            fig.update_layout(**PLOT_STYLE, yaxis=dict(autorange="reversed"),
                               showlegend=False, coloraxis_showscale=False)
            st.plotly_chart(fig, width='stretch')
        else:
            st.info("No TV shows match the current filters.")

    combined = pd.concat(
        [movie_genres.rename("Movie"), tv_genres.rename("TV Show")], axis=1
    ).fillna(0).sort_values("Movie", ascending=False).head(n)
    fig = px.bar(
        combined, barmode="group", title="Movies vs TV Show Genres",
        labels={"value": "Titles", "index": "Genre"},
        color_discrete_sequence=[NETFLIX_RED, "#B3B3B3"],
    )
    fig.update_layout(**PLOT_STYLE)
    st.plotly_chart(fig, width='stretch')

    fig = px.box(
        df, x="genre_count", color="type", title="Number of Genres per Title",
        color_discrete_sequence=[NETFLIX_RED, "#B3B3B3"],
    )
    fig.update_layout(**PLOT_STYLE)
    st.plotly_chart(fig, width='stretch')

# ---------------------------- COUNTRY & LANGUAGE ----------------------------
with tab_geo:
    n = st.slider("Number of top countries to show", 5, 25, 15, key="country_n")

    country_counts = explode_col(df, "country").value_counts()
    c1, c2 = st.columns([1.3, 1])
    with c1:
        fig = px.bar(
            country_counts.head(n), orientation="h",
            title=f"Top {n} Content-Producing Countries",
            labels={"value": "Titles", "index": "Country"},
            color_discrete_sequence=[NETFLIX_RED],
        )
        fig.update_layout(**PLOT_STYLE, yaxis=dict(autorange="reversed"),
                           showlegend=False, coloraxis_showscale=False)
        st.plotly_chart(fig, width='stretch')

    with c2:
        map_df = country_counts.rename("titles").rename_axis("country").reset_index()
        fig = px.choropleth(
            map_df, locations="country", locationmode="country names",
            color="titles", color_continuous_scale="Reds",
            title="Titles by Country (map)",
        )
        fig.update_layout(**PLOT_STYLE)
        st.plotly_chart(fig, width='stretch')

    st.divider()
    n2 = st.slider("Number of top languages to show", 5, 25, 15, key="lang_n")
    movie_lang = df[df["type"] == "Movie"]["language"].value_counts()
    tv_lang = df[df["type"] == "TV Show"]["language"].value_counts()
    language_counts = df["language"].value_counts()

    c3, c4, c5 = st.columns(3)
    with c3:
        fig = px.bar(movie_lang.head(n2), orientation="h", title="Top Movie Languages",
                      color_discrete_sequence=[NETFLIX_RED])
        fig.update_layout(**PLOT_STYLE, yaxis=dict(autorange="reversed"),
                           showlegend=False, coloraxis_showscale=False)
        st.plotly_chart(fig, width='stretch')
    with c4:
        fig = px.bar(tv_lang.head(n2), orientation="h", title="Top TV Show Languages",
                      color_discrete_sequence=[VIBRANT_TEAL])
        fig.update_layout(**PLOT_STYLE, yaxis=dict(autorange="reversed"),
                           showlegend=False, coloraxis_showscale=False)
        st.plotly_chart(fig, width='stretch')
    with c5:
        fig = px.bar(language_counts.head(n2), orientation="h", title="Top Languages Overall",
                      color_discrete_sequence=[VIBRANT_GOLD])
        fig.update_layout(**PLOT_STYLE, yaxis=dict(autorange="reversed"),
                           showlegend=False, coloraxis_showscale=False)
        st.plotly_chart(fig, width='stretch')

# ---------------------------- RATINGS & POPULARITY ----------------------------
with tab_rating:
    c1, c2 = st.columns(2)
    with c1:
        fig = px.histogram(
            df, x="vote_average", nbins=30, color="type", barmode="overlay",
            title="Distribution of Ratings",
            color_discrete_sequence=[NETFLIX_RED, "#B3B3B3"],
        )
        fig.update_layout(**PLOT_STYLE)
        st.plotly_chart(fig, width='stretch')
    with c2:
        fig = px.histogram(
            df, x="popularity", nbins=30, color="type", barmode="overlay",
            title="Distribution of Popularity",
            color_discrete_sequence=[NETFLIX_RED, "#B3B3B3"],
        )
        fig.update_layout(**PLOT_STYLE)
        st.plotly_chart(fig, width='stretch')

    fig = px.scatter(
        df, x="vote_average", y="popularity", size="vote_count", color="type",
        hover_name="title", title="Rating vs Popularity",
        color_discrete_sequence=[NETFLIX_RED, "#B3B3B3"], size_max=40,
    )
    fig.update_layout(**PLOT_STYLE)
    st.plotly_chart(fig, width='stretch')

    fig = px.scatter(
        df, x="year_added", y="popularity", color="type", hover_name="title",
        title="Popularity of Content Added Over Time",
        color_discrete_sequence=[NETFLIX_RED, "#B3B3B3"],
    )
    fig.update_layout(**PLOT_STYLE)
    st.plotly_chart(fig, width='stretch')

    fig = px.scatter(
        df, x="vote_count", y="popularity", size="vote_average", color="type",
        hover_name="title", title="Popularity vs Vote Count",
        color_discrete_sequence=[NETFLIX_RED, "#B3B3B3"], size_max=40,
    )
    fig.update_layout(**PLOT_STYLE)
    st.plotly_chart(fig, width='stretch')

    c3, c4 = st.columns([1, 1.3])
    with c3:
        num_cols = ["vote_average", "vote_count", "popularity", "release_year", "year_added"]
        corr = df[num_cols].corr()
        fig = px.imshow(
            corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
            title="Correlation Heatmap",
        )
        fig.update_layout(**PLOT_STYLE)
        st.plotly_chart(fig, width='stretch')
        st.caption(
            "⚠️ `year_added` reflects the dataset's fixed sampling scheme, not real "
            "release timing — interpret correlations involving it with caution."
        )
    with c4:
        st.subheader("🏆 Top 20 Titles by Popularity")
        top20 = df.sort_values("popularity", ascending=False)[
            ["title", "type", "popularity", "vote_average", "vote_count"]
        ].head(20).reset_index(drop=True)
        top20.index += 1
        st.dataframe(top20, width='stretch', height=480)

# ---------------------------- DIRECTORS & CAST ----------------------------
with tab_people:
    n = st.slider("Number of people to show", 5, 30, 20, key="people_n")
    c1, c2 = st.columns(2)
    with c1:
        directors = explode_col(df, "director").value_counts()
        fig = px.bar(
            directors.head(n), orientation="h", title=f"Top {n} Directors",
            labels={"value": "Titles", "index": "Director"},
            color_discrete_sequence=[NETFLIX_RED],
        )
        fig.update_layout(**{**PLOT_STYLE, "height": 650}, yaxis=dict(autorange="reversed"),
                           showlegend=False, coloraxis_showscale=False)
        st.plotly_chart(fig, width='stretch')
    with c2:
        cast = explode_col(df, "cast").value_counts()
        fig = px.bar(
            cast.head(n), orientation="h", title=f"Top {n} Actors",
            labels={"value": "Titles", "index": "Actor"},
            color_discrete_sequence=[VIBRANT_TEAL],
        )
        fig.update_layout(**{**PLOT_STYLE, "height": 650}, yaxis=dict(autorange="reversed"),
                           showlegend=False, coloraxis_showscale=False)
        st.plotly_chart(fig, width='stretch')

# ---------------------------- TITLE EXPLORER ----------------------------
with tab_explorer:
    st.subheader("🔍 Search & Browse Titles")
    search = st.text_input("Search by title", "")
    view_cols = [
        "title", "type", "genres", "country", "language", "release_year",
        "vote_average", "vote_count", "popularity", "director",
    ]
    view = df[view_cols].copy()
    if search:
        view = view[view["title"].str.contains(search, case=False, na=False)]

    sort_col = st.selectbox("Sort by", options=view_cols, index=view_cols.index("popularity"))
    sort_desc = st.toggle("Descending", value=True)
    view = view.sort_values(sort_col, ascending=not sort_desc)

    st.dataframe(view, width='stretch', height=550)
    st.caption(f"Showing {len(view):,} titles.")


# ---------------------------- ABOUT ----------------------------
with tab_about:
    st.subheader("About this dataset")
    st.markdown(
        f"""
This dashboard is built on a combined Netflix Movies + TV Shows dataset
(**{len(df_raw):,}** titles total: {(df_raw['type'] == 'Movie').sum():,} movies,
{(df_raw['type'] == 'TV Show').sum():,} TV shows), cleaned and feature-engineered
following the accompanying EDA notebook.

**Cleaning steps applied**
- Dropped `budget` / `revenue` (movies-only) before combining datasets.
- Dropped `duration` (missing for all movie rows).
- Filled missing `director`, `cast`, `country`, `description`, `genres` with `"No Data"`.
- Split compound genre labels (*Action & Adventure*, *Sci-Fi & Fantasy*, *War & Politics*)
  into their component genres.
- Recoded stray `"Unknown"` genre entries to `"Romance"` (manually verified in the source notebook).

**Features engineered**
- `month_added`, `year_added` — parsed from `date_added`.
- `genre_count`, `director_count`, `cast_count` — counts of comma-separated values.

**Known limitations**
- The dataset uses a **fixed sampling of ~2,000 titles per year**, so it is *not*
  representative of Netflix's actual year-over-year content growth.
- `duration` is unusable across the combined dataset (missing for all movies).
- `popularity`, `vote_count`, and `vote_average` are a **snapshot in time**, not
  live metrics.
- Several fields (director, cast, country, genres) contain multiple comma-separated
  values per row and were split/exploded for frequency-based charts.

**Key insights (from the source EDA)**
- Drama is the most common genre.
- English is the dominant language.
- The United States contributes the most titles.
- Popularity tracks audience engagement (vote count) more closely than average rating.
- Netflix's catalogue spans a large number of countries, reflecting global reach.
"""
    )

    with st.expander("Raw data sample"):
        st.dataframe(df_raw.sample(min(20, len(df_raw))), width='stretch')
