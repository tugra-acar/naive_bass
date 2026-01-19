import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from bayes_model import p5_given_feature, bayes_inverse

def five_star_rate(df):
    """Return overall P(rating = 5)"""
    return (df["rating"] == 5).mean()

def five_star_by_feature(df, feature):
    """P(5★ | feature=value) for each value"""
    result = df.groupby(feature)["rating"].apply(
        lambda x: (x == 5).mean()
    )
    return result.sort_values(ascending=False)

def five_star_by_two_features(df, f1, f2):
    """P(5★ | f1 AND f2)"""
    g = df.groupby([f1, f2])["rating"].apply(lambda x: (x == 5).mean())
    return g.sort_values(ascending=False)

def category_distribution(df, feature):
    """Count distribution of categories"""
    return df[feature].value_counts()

def plot_5star_correlation(df):
    """Correlation between features and five star ratings"""
    df = df.copy()
    df["is_five"] = (df["rating"] == 5).astype("int64")

    numeric = df.select_dtypes(include=["int64", "float64"])
    corr_mat = numeric.corr()

    plt.figure(figsize=(16,12))
    sns.heatmap(corr_mat, cmap="coolwarm", center=0)
    plt.title("Correlation with 5★")
    plt.show()

    print("\n=== Correlation with 5★ ===")
    print(corr_mat["is_five"].sort_values(ascending=False))

def get_unique_artists(df):
    """
    Returns a sorted list of all unique artist names in the dataframe.
    """
    if 'primary_artist_name' in df.columns:
        unique_artists = df['primary_artist_name'].dropna().unique()
    elif 'artist_names' in df.columns:
        unique_artists = df['artist_names'].dropna().unique()
    else:
        return []

    return sorted(unique_artists.tolist())

def personal_analysis(user_name, full_df, session_df, features):
    """
    full_df: preprocessed global data
    session_df: user-specific ratings merged with tracks
    features: incelenecek feature listesi
    
    prints a personal profile
    """
    print("\n" + "*"*60)
    print(f" PERSONAL BAYES REPORT — {user_name}")
    print("*"*60)

    # Merge session ratings with track features
    merged = session_df.merge(full_df, on="track_id", how="inner")

    # Filter: Personal 5★ songs
    df5 = merged[merged["rating"] == 5]

    print(f"Total rated songs: {len(merged)}")
    print(f"5★ rate: {len(df5) / len(merged):.3f}")

    personal_summary = {}

    for feat_key, feat_name in features:
        # P(5 | F)
        p5_F = p5_given_feature(merged, feat_key, laplace=1)
        p5_F = pd.Series(p5_F).sort_values(ascending=False)

        # P(F | 5)
        PF_5 = bayes_inverse(merged, feat_key, laplace=1)
        PF_5 = pd.Series(PF_5).sort_values(ascending=False)

        print(f"\n--- P(5★ | {feat_name}) top 5 ---")
        print(p5_F.head(5))

        personal_summary[feat_name] = {
            "p5_given_feature": p5_F.head(5),
            "feature_given_5": PF_5.head(5)
        }
    return personal_summary

def group_analysis(person_summaries):
    print("\n" + "="*60)
    print(" GROUP-LEVEL BAYES REPORT ")
    print("="*60)

    group_results = {}
    feature_names = next(iter(person_summaries.values())).keys()

    for feat_name in feature_names:
        frames = []
        for user, summary in person_summaries.items():
            p5_given_F = summary[feat_name]["p5_given_feature"]
            p5_given_F.name = user
            frames.append(p5_given_F)

        combined = pd.concat(frames, axis=1).fillna(0)

        # GROUP AVERAGE (Sum(P)/3)
        group_mean = combined.mean(axis=1).sort_values(ascending=False)

        print(f"\n=== GROUP FAVORITES for {feat_name} ===")
        print(group_mean.head(5))

        group_results[feat_name] = group_mean

    return group_results

def create_track_vectors(df):
    """
    Creates normalized vector representations for tracks.
    Handles text-based mood labels by converting them to binary (0/1).
    """
    vect_df = df.copy()
    
    # ---------------------------------------------------------
    # 1. PRE-PROCESSING: Convert Binary Text Labels to Numbers
    # ---------------------------------------------------------
    
    mood_mappings = {
        'ab_danceability_value':    {'danceable': 1.0, 'not_danceable': 0.0},
        'ab_mood_acoustic_value':   {'acoustic': 1.0, 'not_acoustic': 0.0},
        'ab_mood_aggressive_value': {'aggressive': 1.0, 'not_aggressive': 0.0},
        'ab_mood_electronic_value': {'electronic': 1.0, 'not_electronic': 0.0},
        'ab_mood_happy_value':      {'happy': 1.0, 'not_happy': 0.0},
        'ab_mood_party_value':      {'party': 1.0, 'not_party': 0.0},
        'ab_mood_relaxed_value':    {'relaxed': 1.0, 'not_relaxed': 0.0},
        'ab_mood_sad_value':        {'sad': 1.0, 'not_sad': 0.0}
    }

    # Converting to map for data compatibility
    for col, mapping in mood_mappings.items():
        if col in vect_df.columns:
            vect_df[col] = vect_df[col].map(mapping)
            vect_df[col] = vect_df[col].fillna(0.0)

    # ---------------------------------------------------------
    # 3. NUMERICAL FEATURES (w/ Scaling)
    # ---------------------------------------------------------
    
    if 'duration_ms' in vect_df.columns:
        vect_df['log_duration'] = np.log1p(pd.to_numeric(vect_df['duration_ms'], errors='coerce').fillna(0))
    
    if 'track_popularity' in vect_df.columns:
        vect_df['log_popularity'] = np.log1p(pd.to_numeric(vect_df['track_popularity'], errors='coerce').fillna(0))

    if 'available_markets_count' in vect_df.columns:
        vect_df['log_markets'] = np.log1p(pd.to_numeric(vect_df['available_markets_count'], errors='coerce').fillna(0))
        

    num_cols = ['log_duration', 'log_popularity', 'log_markets', 'album_release_year'] + list(mood_mappings.keys())
    
    # Only numerical values
    valid_num_cols = []
    for col in num_cols:
        if col in vect_df.columns:
            # For compatibility problems - error 
            vect_df[col] = pd.to_numeric(vect_df[col], errors='coerce').fillna(0)
            
            c_min = vect_df[col].min()
            c_max = vect_df[col].max()
            if c_max - c_min != 0:
                vect_df[col] = (vect_df[col] - c_min) / (c_max - c_min)
            else:
                vect_df[col] = 0.0
            valid_num_cols.append(col)

    # ---------------------------------------------------------
    # 3. CATEGORICAL FEATURES (One-Hot Encoding)
    # ---------------------------------------------------------
    cat_cols = [
        'explicit', 
        'ab_timbre_value', 
        'ab_genre_dortmund_value', 
        'ab_genre_rosamerica_value',
        'ab_gender_value',
        'ab_voice_instrumental_value'
    ]
    
    valid_cats = [c for c in cat_cols if c in vect_df.columns]
    
    # Convert boolean types to string
    dummy_df = pd.get_dummies(vect_df[valid_cats].astype(str), prefix=valid_cats)
    print(dummy_df.head())
    
    # ---------------------------------------------------------
    # 3. MERGE & NORMALIZE
    # ---------------------------------------------------------
    
    final_df = pd.concat([vect_df[valid_num_cols], dummy_df], axis=1)
    final_df = final_df.fillna(0)
    
    matrix = final_df.values
    track_ids = vect_df['track_id'].values
    
    # Normalization (Unit Vector)
    matrix = matrix.astype(float)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1
    normalized_matrix = matrix / norms
    
    embeddings_dict = {tid: row for tid, row in zip(track_ids, normalized_matrix)}
    
    return embeddings_dict, list(final_df.columns), normalized_matrix, track_ids
    """
    Features on the vector:
    ['log_duration', 'log_popularity', 'album_release_year', 'ab_danceability_value', 
    'ab_mood_acoustic_value', 'ab_mood_aggressive_value', 'ab_mood_electronic_value', 
    'ab_mood_happy_value', 'ab_mood_party_value', 'ab_mood_relaxed_value', 
    'ab_mood_sad_value', 'explicit_False', 'explicit_True', 'ab_timbre_value_bright', 
    'ab_timbre_value_dark', 'ab_genre_dortmund_value_electronic', 'ab_genre_rosamerica_value_dan', 
    'ab_genre_rosamerica_value_hip', 'ab_genre_rosamerica_value_pop', 'ab_genre_rosamerica_value_rhy', 
    'ab_gender_value_female', 'ab_gender_value_male', 'ab_voice_instrumental_value_voice']
    """

def create_single_embedding(track_dict, full_df, feature_columns):
    """
    Generates a normalized embedding vector for a single track dictionary.
    
    This function ensures the single track is processed exactly like the training data
    
    Args:
        track_dict (dict): Dictionary containing raw track features.
        full_df (pd.DataFrame): The global dataset used for calculating min/max stats.
        feature_columns (list): The ordered list of feature names from the main vectorizer.
        
    Returns:
        np.array: A 1D numpy array representing the normalized track vector.
    """
    # 1. Convert dictionary to single-row DataFrame
    single_df = pd.DataFrame([track_dict])
    
    # ---------------------------------------------------------
    # 1. PRE-PROCESSING: Map Text Labels to Binary
    # ---------------------------------------------------------
    mood_mappings = {
        'ab_danceability_value':    {'danceable': 1.0, 'not_danceable': 0.0},
        'ab_mood_acoustic_value':   {'acoustic': 1.0, 'not_acoustic': 0.0},
        'ab_mood_aggressive_value': {'aggressive': 1.0, 'not_aggressive': 0.0},
        'ab_mood_electronic_value': {'electronic': 1.0, 'not_electronic': 0.0},
        'ab_mood_happy_value':      {'happy': 1.0, 'not_happy': 0.0},
        'ab_mood_party_value':      {'party': 1.0, 'not_party': 0.0},
        'ab_mood_relaxed_value':    {'relaxed': 1.0, 'not_relaxed': 0.0},
        'ab_mood_sad_value':        {'sad': 1.0, 'not_sad': 0.0}
    }

    for col, mapping in mood_mappings.items():
        if col in single_df.columns:
            single_df[col] = single_df[col].map(mapping).fillna(0.0)

    # ---------------------------------------------------------
    # 2. LOG TRANSFORMATION 
    # ---------------------------------------------------------
    # Apply log1p to reduce the impact of outliers in duration/popularity
    if 'duration_ms' in single_df.columns:
        single_df['log_duration'] = np.log1p(pd.to_numeric(single_df['duration_ms'], errors='coerce').fillna(0))
    if 'track_popularity' in single_df.columns:
        single_df['log_popularity'] = np.log1p(pd.to_numeric(single_df['track_popularity'], errors='coerce').fillna(0))

    # ---------------------------------------------------------
    # 3. NUMERICAL SCALING (Using Global Statistics)
    # ---------------------------------------------------------
    # Define columns to scale
    num_cols = ['log_duration', 'log_popularity', 'log_markets', 'album_release_year'] + list(mood_mappings.keys())
    
    # Create a copy of full_df to calculate current min/max stats
    full_df_proc = full_df.copy()
    if 'duration_ms' in full_df_proc: full_df_proc['log_duration'] = np.log1p(full_df_proc['duration_ms'])
    if 'track_popularity' in full_df_proc: full_df_proc['log_popularity'] = np.log1p(full_df_proc['track_popularity'])
    if 'available_markets_count' in full_df_proc: full_df_proc['log_markets'] = np.log1p(full_df_proc['available_markets_count'])
    
    # Scale each column using (val - min) / (max - min)
    for col in num_cols:
        if col in single_df.columns and col in full_df_proc.columns:
            c_min = full_df_proc[col].min()
            c_max = full_df_proc[col].max()
            
            val = pd.to_numeric(single_df[col], errors='coerce').fillna(0)
            
            if c_max - c_min != 0:
                single_df[col] = (val - c_min) / (c_max - c_min)
            else:
                single_df[col] = 0.0

    # ---------------------------------------------------------
    # 4. ONE-HOT ENCODING & ALIGNMENT
    # ---------------------------------------------------------
    cat_cols = [
        'explicit', 'ab_timbre_value', 'ab_genre_dortmund_value', 
        'ab_genre_rosamerica_value', 'ab_gender_value', 'ab_voice_instrumental_value'
    ]
    valid_cats = [c for c in cat_cols if c in single_df.columns]
    
    dummy_single = pd.get_dummies(single_df[valid_cats].astype(str), prefix=valid_cats)
    
    valid_num_cols = [c for c in num_cols if c in single_df.columns]
    processed_part = pd.concat([single_df[valid_num_cols], dummy_single], axis=1)
    
    final_vector_df = processed_part.reindex(columns=feature_columns, fill_value=0.0)
    
    # ---------------------------------------------------------
    # 5. L2 NORMALIZATION (Unit Vector)
    # ---------------------------------------------------------
    vec = final_vector_df.values[0]
    
    # Calculate norm 
    norm = np.linalg.norm(vec)
    
    # Avoid division by zero
    if norm == 0:
        return vec
    
    # Return unit vector (direction only)
    return vec / norm

    """
    HOW TO USE:

    all_embeddings, feature_names = create_track_embeddings(tracks_df)
    my_song = {
        'track_id': 'new_song_1',
        'duration_ms': 250000,
        'track_popularity': 55,
        'ab_genre_dortmund_value': 'rock',
        'explicit': False,
        # ... other features ...
    }

    # Give feature_names to protect the order
    single_vector = create_single_embedding(my_song, tracks_df, feature_names)
    similarity = np.dot(single_vector, all_embeddings['some_other_id'])
    this will give the dot product between these two vector so if similarity >> means these two are similar
    """








