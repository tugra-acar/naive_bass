import pandas as pd

def load_tracks(path="data/tracks.csv"):
    df = pd.read_csv(path)
    return preprocess_tracks(df)

def load_ratings(path="data/ratings.csv"):
    return pd.read_csv(path)

def load_user_ratings(path="data/user_ratings.csv"):
    return pd.read_csv(path)

def load_session(path="data/session_ratings.csv"):
    df = pd.read_csv(path)
    df = df.rename(columns={"song_id": "track_id"})
    return df

def merge_tracks_ratings(tracks, ratings):
    return ratings.merge(tracks, left_on="song_id", right_on="track_id")

def preprocess_tracks(df):
    df = df.copy()

    df["explicit"] = df["explicit"].astype(int)

    df["num_artists"] = df["artist_names"].apply(lambda x: len(x.split(",")))
    df = df.drop(columns=["artist_names"])

    # --- BINARY columns ---
    binary_cols = [
        "ab_danceability_value",
        "ab_mood_acoustic_value",
        "ab_mood_aggressive_value",
        "ab_mood_electronic_value",
        "ab_mood_happy_value",
        "ab_mood_party_value",
        "ab_mood_relaxed_value",
        "ab_mood_sad_value"
    ]

    for col in binary_cols:
        df[col] = df[col].map(lambda x: 1 if not x.startswith("not_") else 0)

    df["voice_flag"] = df["ab_voice_instrumental_value"].map({
        "voice": 1,
        "instrumental": 0
    })
    df = df.drop(columns=["ab_voice_instrumental_value"])

    # --- gender (one-hot encode) ---
    df = pd.get_dummies(df, columns=["ab_gender_value"], prefix="gender")

    # --- timbre & genre one-hot ---
    #df = pd.get_dummies(df, columns=[
    #    "ab_genre_dortmund_value",
    #    "ab_genre_rosamerica_value"
    #    "ab_timbre_value"
    #])
    
    return df


