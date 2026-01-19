# Part 4: Monte Carlo Simulation 
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import sys
import random
from tqdm import tqdm  # Just for the aesthetics

# Import Recommender Engine 
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

try:
    from src.recommender import get_engine
except ImportError:
    from recommender import get_engine

# ==========================================
# 1. USER BOT 
# ==========================================
class UserBot:
    """
    It acts like a real person
    Since our tests must be include 500-1000 observations
    we created a simulator
    """
    def __init__(self, engine):
        self.vectors = engine.vectors_dict
        self.track_ids = engine.track_ids_list
        
        self.target_id = random.choice(self.track_ids)
        if self.target_id in self.vectors:
            self.target_vector = self.vectors[self.target_id]
        else:
            dim = engine.vector_matrix.shape[1]
            self.target_vector = np.random.rand(dim)
            self.target_vector /= np.linalg.norm(self.target_vector)

    def rate_song(self, track_id):
        """
        Simulated user ratings
        """
        if track_id not in self.vectors:
            return np.random.randint(1, 3) 
        
        vec = self.vectors[track_id]
        similarity = np.dot(self.target_vector, vec)
        
        # Noise to prevent over deterministic values
        similarity += np.random.normal(0, 0.05)
        
        if similarity > 0.85: return 5
        elif similarity > 0.65: return 4
        elif similarity > 0.40: return 3
        elif similarity > 0.20: return 2
        else: return 1

# ==========================================
# 2. MODELS
# ==========================================
class ModelPersonalized:
    """ Model A """
    def __init__(self, engine):
        self.engine = engine
        self.name = "Model A (Personalized)"

    def recommend(self, history, k, exclude_ids):
        recs = self.engine.get_recommendations(history, topk=k)
        
        # ID's of the songs
        return [r[0] for r in recs]

class ModelPopularity:
    """ Model B """
    def __init__(self, engine):
        self.engine = engine
        self.name = "Model B (Popularity)"

    def recommend(self, history, k, exclude_ids):
        recs = self.engine.recommend_popular(k, exclude_ids)

        # ID's of the songs
        return [r[0] for r in recs]

# ==========================================
# 3. MONTE CARLO ENGINE
# ==========================================
class MonteCarloSimulator:
    def __init__(self):
        self.engine = self._load_engine()
        
        self.model_a = ModelPersonalized(self.engine)
        self.model_b = ModelPopularity(self.engine)

    def _load_engine(self):
        original_cwd = os.getcwd()
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        data_dir = os.path.join(base_dir, 'data')
        try:
            if os.path.exists(data_dir): os.chdir(data_dir)
            engine = get_engine()
            return engine
        finally:
            os.chdir(original_cwd)

    def run_single_session(self, model, user, max_rounds=10, k=5):
        """One user and one session"""
        history = []
        # Already suggested songs
        exclude_ids = set()
        
        hit_found = False
        time_to_5 = max_rounds 
        
        # Store avg rating for each round for Learning Curve
        round_avgs = []
        
        for r in range(max_rounds):
            recs = model.recommend(history, k, exclude_ids)
            
            round_ratings = []
            for tid in recs:
                if tid in exclude_ids: continue 
                
                # take rating
                rating = user.rate_song(tid)
                
                interaction = {'spotify_id': tid, 'rating': rating}
                history.append(interaction)
                exclude_ids.add(tid)
                round_ratings.append(rating)
                
                # Hit@k - first 5 stars
                if rating == 5 and not hit_found:
                    hit_found = True
                    time_to_5 = r + 1
            
            # Calculate mean of this specific round
            if round_ratings:
                round_avgs.append(np.mean(round_ratings))
            else:
                round_avgs.append(0)
            
        # Evaluation metrics
        ratings = [x['rating'] for x in history]
        avg_rating = np.mean(ratings) if ratings else 0
        hit_at_k = 1 if hit_found else 0 
        
        return hit_at_k, avg_rating, time_to_5, round_avgs

    def run_experiment(self, num_trials=100):
        print(f"{'='*45}")
        print(f"*** STARTING MONTE CARLO SIMULATION ({num_trials} Trials) ***")
        print(f"{'='*45}")
        
        # Added 'rounds' key to store learning curve data
        results = {'A': {'hit': [], 'avg': [], 'time': [], 'rounds': []},
                   'B': {'hit': [], 'avg': [], 'time': [], 'rounds': []}}
        
        # Loop for user number times
        for i in tqdm(range(num_trials)):
            bot = UserBot(self.engine)
            
            # Model A 
            h_a, a_a, t_a, r_a = self.run_single_session(self.model_a, bot)
            results['A']['hit'].append(h_a)
            results['A']['avg'].append(a_a)
            results['A']['time'].append(t_a)
            results['A']['rounds'].append(r_a)
            
            # Model B 
            # Same taste of music with different model
            h_b, a_b, t_b, r_b = self.run_single_session(self.model_b, bot)
            results['B']['hit'].append(h_b)
            results['B']['avg'].append(a_b)
            results['B']['time'].append(t_b)
            results['B']['rounds'].append(r_b)
            
        self.print_report(results)
        self.plot_results(results)

    def calculate_ci(self, data_a, data_b):
        """ %95 Confidence Interval"""
        diffs = []
        for _ in range(1000):
            sa = np.random.choice(data_a, len(data_a), replace=True)
            sb = np.random.choice(data_b, len(data_b), replace=True)
            diffs.append(np.mean(sa) - np.mean(sb))
        
        low = np.percentile(diffs, 2.5)
        high = np.percentile(diffs, 97.5)
        mean_diff = np.mean(data_a) - np.mean(data_b)
        return mean_diff, low, high

    def print_report(self, res):
        print(f"\n{'='*45}")
        print("📊 MONTE CARLO RESULTS & CONFIDENCE INTERVALS")
        print(f"{'='*45}")
        print(f"{'Metric':<15} | {'Model A (Pers)':<15} | {'Model B (Pop)':<15} | {'Diff [95% CI]':<25}")
        print("-" * 80)
        
        metrics = [('Hit Probability', 'hit'), ('Avg Rating', 'avg'), ('Time to 5*', 'time')]
        
        for name, key in metrics:
            data_a = res['A'][key]
            data_b = res['B'][key]
            
            mu_a = np.mean(data_a)
            mu_b = np.mean(data_b)
            diff, low, high = self.calculate_ci(data_a, data_b)
            
            print(f"{name:<15} | {mu_a:.4f}          | {mu_b:.4f}          | {diff:+.3f} [{low:+.3f}, {high:+.3f}]")
            
        print("-" * 75)

    def plot_results(self, res):
        # Changed layout to 2x2 to fit Learning Curve
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Hit Rate Bar Plot
        axes[0, 0].bar(['Personalized', 'Popularity'], 
                    [np.mean(res['A']['hit']), np.mean(res['B']['hit'])], 
                    color=['purple', 'gray'])
        axes[0, 0].set_title('Hit Probability (Higher is Better)')
        
        # Avg Rating Box Plot
        axes[0, 1].boxplot([res['A']['avg'], res['B']['avg']], labels=['Personalized', 'Popularity'])
        axes[0, 1].set_title('Average Rating Distribution')
        
        # Time to 5 Box Plot
        axes[1, 0].boxplot([res['A']['time'], res['B']['time']], labels=['Personalized', 'Popularity'])
        axes[1, 0].set_title('Time to 5*')

        # 
        # Learning Curve Plot (New 4th Plot)
        rounds_A = np.mean(res['A']['rounds'], axis=0)
        rounds_B = np.mean(res['B']['rounds'], axis=0)
        x_axis = range(1, len(rounds_A) + 1)
        
        axes[1, 1].plot(x_axis, rounds_A, marker='o', label='Model A', color='purple')
        axes[1, 1].plot(x_axis, rounds_B, marker='s', label='Model B', color='gray', linestyle='--')
        
        axes[1, 1].set_title('Learning Curve (Avg Rating per Round)')
        axes[1, 1].set_xlabel('Round')
        axes[1, 1].set_ylabel('Rating')
        axes[1, 1].set_ylim(1, 5)
        axes[1, 1].grid(True, linestyle='--', alpha=0.5)
        axes[1, 1].legend()
        
        plt.tight_layout()
        plt.show()

if __name__ == "__main__":
    sim = MonteCarloSimulator()
    sim.run_experiment(num_trials=3000)
