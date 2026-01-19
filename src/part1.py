from data_loader import load_tracks, load_ratings, merge_tracks_ratings, load_session
from analysis_utils import five_star_rate, plot_5star_correlation, personal_analysis, group_analysis
from bayes_model import p5_given_feature, bayes_inverse, p5_given_two_features
from visualizer import (
    plot_distribution, plot_probability, plot_hist, plot_correlation_heatmap,
    plot_top_categories
)
import pandas as pd
import numpy as np

def print_top_probs(probs, k=10, title=""):
    print("\n" + "*"*len(title))
    print(title)
    print("*"*len(title))

    if isinstance(probs, dict):
        items = list(probs.items())[:k]
    else:
        items = list(probs.items())[:k]

    for key, val in items:
        print(f"{key} → {val:.3f}")

def main():
    print("=== Part 1: Conditional Probability Modeling ===\n")

    # ------------------------
    # LOAD DATA
    # ------------------------
    tracks = load_tracks()
    ratings = load_ratings()
    df = merge_tracks_ratings(tracks, ratings)

    # ------------------------
    # GLOBAL BAYESIAN ANALYSIS FOR SINGLE FEATURES
    # ------------------------
    single_features = [
        ("primary_artist_name", "Artist"),
        ("album_release_year", "Year"),
        ("explicit", "Explicit"),
        ("ab_danceability_value", "Danceable"),
        ("ab_mood_happy_value", "Happy"),
        ("ab_mood_sad_value", "Sad"),
        ("ab_mood_party_value", "Party"),
        ("ab_mood_relaxed_value", "Relaxed"),
        ("ab_timbre_value", "Timbre"),
        ("ab_genre_dortmund_value", "Dortmund Genre"),
        ("ab_genre_rosamerica_value", "Rosamerica Genre"),
    ]

    for feat, feat_name in single_features:
        # P(5★ | F)
        p5_given_F = p5_given_feature(df, feat, laplace=1)
        print_top_probs(p5_given_F, k=10,
                        title=f"P(5★ | {feat_name})")
        # P(F | 5★) via Bayes
        PF_given_5 = bayes_inverse(df, feat, laplace=1)
        print_top_probs(PF_given_5, k=10,
                        title=f"P({feat_name} | 5★)")

    
    # ------------------------
    # FEATURE INTERACTIONS: P(5★ | F1, F2)
    # ------------------------

    interaction_features = [
        ("primary_artist_name", "ab_genre_dortmund_value", "Artist & Dortmund Genre"),
        ("primary_artist_name", "ab_timbre_value", "Artist & Timbre"),
        ("ab_mood_happy_value", "ab_timbre_value", "Happy & Timbre"),
        ("ab_mood_party_value", "ab_genre_dortmund_value", "Party & Dortmund Genre"),
        ("ab_mood_relaxed_value", "ab_genre_rosamerica_value", "Relaxed & Rosamerica Genre"),
    ]

    for f1, f2, desc in interaction_features:
        p_joint = p5_given_two_features(df, f1, f2, laplace=1)

        print_top_probs(
            p_joint,
            k=10,
            title=f"P(5★ | {desc}) (Top 10)"
        )



    # ------------------------
    # GENERAL OVERVIEW
    # ------------------------
    print("TOTAL songs:", len(df))
    print("5★ rate:", five_star_rate(df))

    # Rating distribution
    plot_distribution(df, "rating", title="Rating Distribution")

    # ------------------------
    # DISTRIBUTIONS FOR FEATURES
    # ------------------------
    # Top artists with most songs
    plot_top_categories(df, "primary_artist_name", top=10, title="Top 10 Artists by Count")

    # Year distribution
    plot_distribution(df, "album_release_year", title="Song Count by Release Year")

    # Popularity distribution
    plot_hist(df, "track_popularity", bins=20, title="Track Popularity Histogram")

    # ------------------------
    # 5★-ONLY PROFILE (P(F | 5))
    # ------------------------
    df5 = df[df["rating"] == 5]

    plot_top_categories(df5, "primary_artist_name", top=10, title="Top Artists Among 5★ Songs")
    plot_distribution(df5, "album_release_year", title="Release Year Among 5★ Songs")

    # ------------------------
    # CONDITIONAL PROBABILITY: P(5 | Feature)
    # ------------------------
    p_artist = pd.Series(p5_given_feature(df, "primary_artist_name"))
    plot_probability(p_artist[:20], "P(5★ | Artist)")

    p_year = pd.Series(p5_given_feature(df, "album_release_year"))
    plot_probability(p_year, "P(5★ | Album Release Year)")

    df["pop_bin"] = pd.cut(df["track_popularity"], bins=[0,20,40,60,80,100], labels=["0-20","20-40","40-60","60-80","80-100"])
    p_pop = p5_given_feature(df, "pop_bin")
    plot_probability(pd.Series(p_pop).head(20), "P(5★ | Popularity)")


    # ------------------------
    # BAYES: P(Feature | 5★)
    # ------------------------
    p_artist_given5 = bayes_inverse(df, "primary_artist_name")
    plot_probability(pd.Series(p_artist_given5).head(20), "P(5★ | Artist)")


    p_year_given5 = pd.Series(bayes_inverse(df, "album_release_year"))
    plot_probability(p_year_given5, "P(Year | 5★)")

    # ------------------------
    # MULTI-FEATURE CONDITIONAL
    # ------------------------
    p_combo = p5_given_two_features(df, "primary_artist_name", "album_release_year")
    print("\nTop P(5★ | Artist & Year):")
    for (artist, year), prob in list(p_combo.items())[:10]:
        print(f"{artist}, {year} → {prob:.2f}")

    # ------------------------
    # CORRELATION ANALYSIS (mood features)
    # ------------------------
    numeric_mood = [
        "ab_danceability_value",
        "ab_mood_happy_value",
        "ab_mood_sad_value",
        "ab_mood_party_value",
        "ab_mood_relaxed_value"
    ]
    plot_correlation_heatmap(df[numeric_mood], title="Mood Features Correlation")

    plot_5star_correlation(df)

    # =====================================================
    # PERSONAL + GROUP ANALYSIS
    # =====================================================

    print("\n=== PERSONAL AND GROUP ANALYSIS ===\n")

    # (1) load session files
    session_files = {
        "Damla": "data/session_damla.csv",
        "Kerim": "data/session_kerim.csv",
        "Tugra": "data/session_tugra.csv"
    }

    features = [
        ("primary_artist_name", "Artist"),
        ("ab_genre_dortmund_value", "Genre Dortmund"),
        ("ab_genre_rosamerica_value", "Genre Rosa"),
        ("ab_timbre_value", "Timbre"),
        ("ab_mood_happy_value", "Happy"),
        ("ab_mood_party_value", "Party"),
        ("ab_mood_relaxed_value", "Relaxed"),
    ]

    personal_summaries = {}

    for user, path in session_files.items():
        session_df = load_session(path)
        personal_summaries[user] = personal_analysis(
            user, tracks, session_df, features
        )

    group_model = group_analysis(personal_summaries)
    for feat_name, series in group_model.items():
        print(f"\n--- GROUP FAVORITES for {feat_name} (Top 5) ---")
        print(series.head(5))


    print("\n=== ANALYSIS COMPLETE ===")


if __name__ == "__main__":
    main()

