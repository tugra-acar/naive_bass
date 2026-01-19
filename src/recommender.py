"""
Music Recommendation System for Tune Duel Competition
ALL-IN-ONE MODULE (No external dependencies)
"""
import pandas as pd
import numpy as np
from typing import List, Dict, Tuple, Any
import os

# =========================================================
# 1. HELPER FUNCTIONS (Internal Definitions)
# =========================================================

def p5_given_feature(df, feature, laplace=1):
    """
    Internal Bayes Logic: Calculates P(5 | Feature) with Laplace smoothing
    """
    results = {}
    if feature not in df.columns:
        return {}
        
    for f_value in df[feature].unique():
        subset = df[df[feature] == f_value]
        count_f = len(subset)
        count_5_and_f = (subset["rating"] == 5).sum()
        prob = (count_5_and_f + laplace) / (count_f + 3 * laplace)
        results[f_value] = prob
    return results

def create_track_vectors(df):
    """
    Internal Vector Logic: Creates normalized vectors from dataframe
    """
    vect_df = df.copy()
    
    # 1. Mood Mapping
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
        if col in vect_df.columns:
            vect_df[col] = vect_df[col].map(mapping).fillna(0.0)

    # 2. Log Transforms
    if 'duration_ms' in vect_df.columns:
        vect_df['log_duration'] = np.log1p(pd.to_numeric(vect_df['duration_ms'], errors='coerce').fillna(0))
    if 'track_popularity' in vect_df.columns:
        vect_df['log_popularity'] = np.log1p(pd.to_numeric(vect_df['track_popularity'], errors='coerce').fillna(0))
    if 'available_markets_count' in vect_df.columns:
        vect_df['log_markets'] = np.log1p(pd.to_numeric(vect_df['available_markets_count'], errors='coerce').fillna(0))
    elif 'markets' in vect_df.columns:
        vect_df['log_markets'] = np.log1p(pd.to_numeric(vect_df['markets'], errors='coerce').fillna(0))

    # 3. Scaling
    num_cols = ['log_duration', 'log_popularity', 'log_markets', 'album_release_year'] + list(mood_mappings.keys())
    valid_num_cols = []
    
    for col in num_cols:
        if col in vect_df.columns:
            vect_df[col] = pd.to_numeric(vect_df[col], errors='coerce').fillna(0)
            c_min, c_max = vect_df[col].min(), vect_df[col].max()
            if c_max != c_min:
                vect_df[col] = (vect_df[col] - c_min) / (c_max - c_min)
            else:
                vect_df[col] = 0.0
            valid_num_cols.append(col)

    # 4. One-Hot Encoding
    cat_cols = ['explicit', 'ab_timbre_value', 'ab_genre_dortmund_value', 
                'ab_genre_rosamerica_value', 'ab_gender_value', 'ab_voice_instrumental_value']
    valid_cats = [c for c in cat_cols if c in vect_df.columns]
    
    # Check if we have categories to encode
    if valid_cats:
        dummy_df = pd.get_dummies(vect_df[valid_cats].astype(str), prefix=valid_cats)
    else:
        dummy_df = pd.DataFrame()
    
    # 5. Merge & Normalize
    final_df = pd.concat([vect_df[valid_num_cols], dummy_df], axis=1).fillna(0)
    matrix = final_df.values.astype(float)
    
    # L2 Norm
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1
    normalized_matrix = matrix / norms
    
    # ID Handling
    if 'track_id' in vect_df.columns:
        track_ids = vect_df['track_id'].values
    elif 'song_id' in vect_df.columns:
        track_ids = vect_df['song_id'].values
    else:
        # Fallback index if no ID
        track_ids = np.array([str(i) for i in range(len(vect_df))])
        
    embeddings_dict = {str(tid).strip(): row for tid, row in zip(track_ids, normalized_matrix)}
    
    return embeddings_dict, list(final_df.columns), normalized_matrix, track_ids

# =========================================================
# 2. RECOMMENDER ENGINE
# =========================================================

RATING_WEIGHTS = {1: -1.0, 2: -0.5, 3: 0.2, 4: 0.6, 5: 1.0}

class RecommenderEngine:
    def __init__(self):
        print(">>> INIT Recommender Engine...")
        
        # 1. Load Tracks
        # Try to read from current directory or one level up
        if os.path.exists('data/tracks.csv'):
            self.tracks_df = pd.read_csv('data/tracks.csv')
        elif os.path.exists('../data/tracks.csv'):
            self.tracks_df = pd.read_csv('../data/tracks.csv')
        else:
            print("ERROR: tracks.csv not found!")
            self.tracks_df = pd.DataFrame()

        # Fix IDs
        self._fix_ids(self.tracks_df, 'track_id')
            
        # 2. Create Vectors (USING INTERNAL FUNCTION)
        print(">>> Creating vectors...")
        try:
            # Here we call the function defined ABOVE in this file
            self.vectors_dict, _, self.vector_matrix, self.track_ids_list = create_track_vectors(self.tracks_df)
            self.id_to_idx = {str(tid).strip(): i for i, tid in enumerate(self.track_ids_list)}
        except Exception as e:
            print(f"VECTOR ERROR: {e}")
            self.vectors_dict = {}

        # 3. Calc Group Quality Score (Bayes)
        print(">>> Calculating Group Quality Scores...")
        try:
            if os.path.exists('data/ratings.csv'):
                ratings_path = 'data/ratings.csv'
            elif os.path.exists('../data/ratings.csv'):
                ratings_path = '../data/ratings.csv'
            else:
                ratings_path = None
                
            if ratings_path:
                ratings_df = pd.read_csv(ratings_path)
                self._fix_ids(ratings_df, 'song_id')
                if 'song_id' in ratings_df.columns:
                    ratings_df.rename(columns={'song_id': 'track_id'}, inplace=True)
                
                # Use internal Bayes function
                song_probs = p5_given_feature(ratings_df, 'track_id', laplace=1)
                self.tracks_df['group_quality_score'] = self.tracks_df['track_id'].map(song_probs).fillna(0)
            else:
                self.tracks_df['group_quality_score'] = 0
                
        except Exception as e:
            print(f"BAYES ERROR: {e}")
            self.tracks_df['group_quality_score'] = 0

    def _fix_ids(self, df, col_name):
        if col_name in df.columns:
            df[col_name] = df[col_name].astype(str).str.strip()
        elif 'song_id' in df.columns:
             df[col_name] = df['song_id'].astype(str).str.strip()
        elif 'track_id' in df.columns:
             df[col_name] = df['track_id'].astype(str).str.strip()

    def get_recommendations(self, song_ratings, topk=5):
        # Dynamic Patience
        if len(song_ratings) > 0:
            good_count = sum(1 for item in song_ratings if item.get('rating', 0) >= 4)
            current_patience = good_count / len(song_ratings)
        else:
            current_patience = 0.5
            
        # Build User Profile
        if not self.vectors_dict: 
            return self.recommend_popular(topk, set())

        vec_dim = self.vector_matrix.shape[1]
        user_vector_sum = np.zeros(vec_dim)
        exclude_ids = set()
        valid_count = 0
        
        for item in song_ratings:
            tid = str(item.get('spotify_id')).strip()
            rating = item.get('rating', 0)
            exclude_ids.add(tid)
            
            if tid in self.vectors_dict:
                user_vector_sum += self.vectors_dict[tid] * RATING_WEIGHTS.get(rating, 0.1)
                valid_count += 1
        
        # Cold Start
        if valid_count == 0 or np.all(user_vector_sum == 0):
            return self.recommend_popular(topk, exclude_ids)
            
        # Normalize & Dot Product
        norm = np.linalg.norm(user_vector_sum)
        user_profile = user_vector_sum / norm if norm > 0 else user_vector_sum
        scores = np.dot(self.vector_matrix, user_profile)
        
        # Add Noise (Exploration)
        if current_patience > 0.6: 
            scores += np.random.normal(0, 0.05, size=scores.shape)
            
        # Sort
        sorted_indices = np.argsort(scores)[::-1]
        recommendations = []
        rec_count = 0
        
        for idx in sorted_indices:
            tid = self.track_ids_list[idx]
            if tid in exclude_ids: continue
            
            display_name = self._get_name(tid)
            recommendations.append((tid, display_name))
            rec_count += 1
            if rec_count >= topk: break
                
        return recommendations
    
    def recommend_popular(self, topk, exclude_ids):
        # Sort by Bayes score if available, else popularity
        if 'group_quality_score' in self.tracks_df.columns and self.tracks_df['group_quality_score'].sum() > 0:
            sort_col = 'group_quality_score'
        elif 'track_popularity' in self.tracks_df.columns:
            sort_col = 'track_popularity'
        else:
            # Absolute fallback
            return [("0yNttAVwMr39qyODHNIkrY", "Never Gonna Give You Up")] * topk

        sorted_df = self.tracks_df.sort_values(sort_col, ascending=False)
        recs = []
        count = 0
        for _, row in sorted_df.iterrows():
            tid = str(row['track_id']).strip()
            if tid in exclude_ids: continue
            recs.append((tid, self._get_name(tid)))
            count += 1
            if count >= topk: break
        return recs

    def _get_name(self, tid):
        try:
            row = self.tracks_df.loc[self.tracks_df['track_id'] == tid]
            if not row.empty:
                t = row['track_name'].values[0]
                a = row['artist_name'].values[0] if 'artist_name' in row.columns else ""
                return f"{t} - {a}" if a else t
        except: pass
        return "Unknown Track"

# =========================================================
# 3. API EXPOSURE
# =========================================================

_ENGINE = None      
def get_engine():
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = RecommenderEngine()
    return _ENGINE

def query(song_ratings: List[Dict[str, Any]], topk: int = 5) -> List[Tuple[str, str]]:
    """
    Main entry point for app.py
    """
    try:
        return get_engine().get_recommendations(song_ratings, topk)
    except Exception as e:
        print(f"QUERY ERROR: {e}")
        # Emergency Fallback
        return [
            ("0yNttAVwMr39qyODHNIkrY", "Never Gonna Give You Up"),
            ("0VjIjW4GlUZAMYd2vXMi3b", "Blinding Lights")
        ][:topk]

if __name__ == "__main__":
    # Test
    print("Testing Recommender...")
    test_ratings = [{'song': 'Test', 'rating': 5, 'spotify_id': 'abc'}]
    print(query(test_ratings, 3))