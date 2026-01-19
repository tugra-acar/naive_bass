# Part 2: User Variability Modeling
from data_loader import load_tracks, load_ratings, merge_tracks_ratings, load_user_ratings
from visualizer import plot_Tu_distribution
import pandas as pd 
import numpy as np
import math
import os

"""
Part 2: User Variability Modeling
Model how many recommendations it takes for users to rate a song 5* using 
geometric and Beta-geometric distributions.
"""

def betaln(a, b):
    return math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)

def calculate_likelihood_score(alpha, beta, t_values):
    log_beta_denom = betaln(alpha, beta)
    n = len(t_values)
    term2_total = n * log_beta_denom
    term1_total = 0
    for t in t_values:
        term1_total += betaln(alpha + 1, beta + t - 1)
    return term1_total - term2_total

def estimate_alpha_beta_grid_search(tu_data):
    print("   [>] Scanning parameters (Grid Search)...")
    
    best_alpha, best_beta = 1.0, 1.0
    best_score = -float('inf')
    
    # brute-force grid search
    for a in np.arange(0.1, 8.0, 0.5):
        for b in np.arange(0.1, 10.0, 0.5):
            score = calculate_likelihood_score(a, b, tu_data)
            if score > best_score:
                best_score, best_alpha, best_beta = score, a, b
                
    # fine-tune around best point
    fine_range_a = np.arange(max(0.1, best_alpha - 1.0), best_alpha + 1.0, 0.05)
    fine_range_b = np.arange(max(0.1, best_beta - 1.0), best_beta + 1.0, 0.05)
    
    for a in fine_range_a:
        for b in fine_range_b:
            score = calculate_likelihood_score(a, b, tu_data)
            if score > best_score:
                best_score, best_alpha, best_beta = score, a, b
                
    return best_alpha, best_beta

def calculate_model_comparison(tu_data, p_geom, alpha, beta):
    """compare geometric vs beta-geometric models"""
    n = len(tu_data)
    
    # geometric model scores
    log_p = math.log(p_geom)
    log_1_p = math.log(1 - p_geom)
    ll_geom = np.sum(tu_data - 1) * log_1_p + n * log_p
    aic_geom = 2*1 - 2*ll_geom

    # beta-geometric model scores
    ll_bgeo = calculate_likelihood_score(alpha, beta, tu_data)
    aic_bgeo = 2*2 - 2*ll_bgeo

    print("\n   --- MODEL COMPARISON (AIC) ---")
    print(f"   Geometric LL: {ll_geom:.2f} | AIC: {aic_geom:.2f}")
    print(f"   Beta-Geo  LL: {ll_bgeo:.2f} | AIC: {aic_bgeo:.2f}")
    
    if aic_bgeo < aic_geom:
        diff = aic_geom - aic_bgeo
        print(f"   🏆 WINNER: BETA-GEOMETRIC (Diff: {diff:.2f})")
    else:
        print(f"   🏆 WINNER: GEOMETRIC")

def calculate_tu(user_df):
    fives = user_df[user_df['rating'] == 5]
    if not fives.empty:
        start_index = user_df['round_idx'].min()
        target_index = fives['round_idx'].min()
        return (target_index - start_index) + 1
    else:
        return None

def manual_mann_whitney_u(x, y):
    """manual implementation of mann-whitney u test"""
    n1, n2 = len(x), len(y)
    if n1 == 0 or n2 == 0: return 0, 1.0, "Insufficient Data"
    
    combined = [(val, 1) for val in x] + [(val, 2) for val in y]
    combined.sort(key=lambda pair: pair[0])
    
    ranks_x = [rank for rank, (val, group_id) in enumerate(combined, 1) if group_id == 1]
    
    U1 = sum(ranks_x) - (n1 * (n1 + 1)) / 2
    U2 = (n1 * n2) - U1
    U = min(U1, U2)
    
    mu_U = (n1 * n2) / 2
    sigma_U = math.sqrt((n1 * n2 * (n1 + n2 + 1)) / 12)
    
    if sigma_U == 0: return U, 1.0, "No Variance"
    z = (U - mu_U) / sigma_U
    p_value = 2 * (1 - 0.5 * (1 + math.erf(abs(z) / math.sqrt(2))))

    orientation = "NO SIGNIFICANT DIFFERENCE"
    if p_value < 0.05:
        # Check rank sum to determine direction
        # Total expected rank for group 1 if distributions were equal
        # This logic simplifies "is group 1 generally larger or smaller?"
        if sum(ranks_x) / n1 > (n1 + n2 + 1) / 2:
            orientation = "👑 MAINSTREAM (Prefers higher popularity)"
        else:
            orientation = "🎸 NICHE (Prefers lower popularity)"
            
    return U, p_value, orientation

def chi_square_test(tu_data, alpha, beta):
    print("\n   --- GOODNESS OF FIT (CHI-SQUARE) ---")
    
    max_k = 10 # after 10 trials is the tail
    observed_counts = np.zeros(max_k)
    
    for t in tu_data:
        idx = min(int(t), max_k) - 1
        observed_counts[idx] += 1
        
    n_total = len(tu_data)
    expected_probs = []
    log_beta_denom = betaln(alpha, beta)
    
    current_sum_prob = 0
    for k in range(1, max_k):
        log_prob = betaln(alpha + 1, beta + k - 1) - log_beta_denom
        prob = math.exp(log_prob)
        expected_probs.append(prob)
        current_sum_prob += prob
        
    tail_prob = max(0.0, 1.0 - current_sum_prob)
    expected_probs.append(tail_prob)
    expected_counts = np.array(expected_probs) * n_total
    
    chi2_stat = 0
    epsilon = 1e-9 
    
    print(f"   {'k':<5} {'Observed':<10} {'Expected':<10}")
    print(f"   {'-'*25}")
    for i in range(max_k):
        obs = observed_counts[i]
        exp = expected_counts[i]
        label = f"{i+1}" if i < max_k-1 else f"{max_k}+"
        print(f"   {label:<5} {int(obs):<10} {exp:.2f}")
        chi2_stat += ((obs - exp) ** 2) / (exp + epsilon)

    df = max_k - 1 - 2 # degree of freedom (params=2)
    critical_values_05 = {
        1: 3.84, 2: 5.99, 3: 7.81, 4: 9.49, 5: 11.07,
        6: 12.59, 7: 14.07, 8: 15.51, 9: 16.92, 10: 18.31
    }
    critical_val = critical_values_05.get(df, 14.07)
    
    print(f"   {'-'*25}")
    print(f"   Chi-Square: {chi2_stat:.4f} (df={df})")
    print(f"   Critical Val: {critical_val} (p=0.05)")
    
    if chi2_stat < critical_val:
        print("   ✅ RESULT: Model FITS (H0 Accepted)")
    else:
        print("   ⚠️ RESULT: Model does NOT fit perfectly")

def main():
    print("=" * 60)
    print("PART 2: USER VARIABILITY MODELING & ANALYSIS")
    print("=" * 60)

    tracks = load_tracks()
    ratings = load_user_ratings()
    # Merge ratings with tracks to get popularity info
    df = merge_tracks_ratings(tracks, ratings)

    # ---------------------------------------------------------
    # STEP 1: TIME-TO-5* ANALYSIS
    # ---------------------------------------------------------
    print("\n[1] ANALYZING USER PATIENCE (Time-to-Hit)")
    print("-" * 60)

    
    tu_series = df.groupby('user_id',).apply(calculate_tu)
    tu_data = tu_series.dropna().values

    print(f"   Users Analyzed: {len(tu_data)} / {df['user_id'].nunique()}")
    print(f"   Mean T_u:       {np.mean(tu_data):.2f} songs")
    print(f"   Variance:       {np.var(tu_data):.2f}")

    # ---------------------------------------------------------
    # STEP 2 & 3: MODEL FITTING
    # ---------------------------------------------------------
    print("\n[2] PROBABILISTIC MODELING")
    print("-" * 60)

    # Geometric
    p_geom = 1 / np.mean(tu_data)
    print(f"   [A] Geometric Model: p = {p_geom:.4f}")

    # Beta-Geometric
    print(f"   [B] Beta-Geometric Model:")
    alpha_hat, beta_hat = estimate_alpha_beta_grid_search(tu_data)
    print(f"       -> Estimated Params: Alpha={alpha_hat:.4f}, Beta={beta_hat:.4f}")

    # ---------------------------------------------------------
    # STEP 4: VISUALIZATION & COMPARISON
    # ---------------------------------------------------------
    
    # Calculate Y values for plotting (Optional if you want to verify math)
    x_vals = np.arange(1, tu_data.max() + 1)
    y_geom = ((1 - p_geom) ** (x_vals - 1)) * p_geom
    log_beta_denom = betaln(alpha_hat, beta_hat)
    y_bgeo = np.exp([betaln(alpha_hat + 1, beta_hat + t - 1) - log_beta_denom for t in x_vals])

    # Plot
    # Ensure visualizer.py has this function defined
    try:
        plot_Tu_distribution(tu_data, x_vals, y_geom, y_bgeo, p_geom, alpha_hat, beta_hat)
    except NameError:
        print("   (Visualizer not found, skipping plot)")

    # Stats
    calculate_model_comparison(tu_data, p_geom, alpha_hat, beta_hat)
    chi_square_test(tu_data, alpha_hat, beta_hat)

    # ---------------------------------------------------------
    # STEP 5: HYPOTHESIS TESTING (INTERNAL GROUPS)
    # ---------------------------------------------------------
    print("\n[3] HYPOTHESIS TEST: POPULARITY vs. PATIENCE")
    print("-" * 60)
    
    fives_df = df[df['rating'] == 5].copy()
    median_pop = fives_df['track_popularity'].median()

    group_pop_users = fives_df[fives_df['track_popularity'] >= median_pop]['user_id'].unique()
    group_niche_users = fives_df[fives_df['track_popularity'] < median_pop]['user_id'].unique()

    tu_pop = tu_series[tu_series.index.isin(group_pop_users)].dropna()
    tu_niche = tu_series[tu_series.index.isin(group_niche_users)].dropna()

    u_stat, p_val, result_internal = manual_mann_whitney_u(tu_pop.values, tu_niche.values)
    
    print(f"   Pop Group Mean T_u:   {tu_pop.mean():.2f} (N={len(tu_pop)})")
    print(f"   Niche Group Mean T_u: {tu_niche.mean():.2f} (N={len(tu_niche)})")
    print(f"   Mann-Whitney p-val:   {p_val:.5f}")
    print(f"   Result: {'Significant Difference found' if p_val < 0.05 else 'No significant difference'}")

    # ---------------------------------------------------------
    # STEP 6: CASE STUDY (OUR GROUP VS GENERAL)
    # ---------------------------------------------------------
    print("\n[4] CASE STUDY: STUDY GROUP vs. GENERAL POPULATION")
    print("-" * 60)

    # 1. General Population Stats
    gen_likes = df[df['rating'] >= 4]
    gen_pops = gen_likes['track_popularity'].dropna().values
    
    print(f"   [General Population] (N={len(gen_pops)})")
    print(f"   Avg Popularity: {np.mean(gen_pops):.2f}")

    # 2. Study Group Stats
    study_files = ['data/session_damla.csv', 'data/session_tugra.csv', 'data/session_kerim.csv']
    group_pops = []

    if 'track_id' not in tracks.columns and 'song_id' in tracks.columns:
        tracks['track_id'] = tracks['song_id']
    tracks['track_id'] = tracks['track_id'].astype(str).str.strip()
    pop_map = tracks.set_index('track_id')['track_popularity'].to_dict()

    print(f"\n   [Study Group Analysis]")
    
    for fname in study_files:
        if os.path.exists(fname):
            try:
                u_df = pd.read_csv(fname)
                if 'song_id' in u_df.columns:
                    u_df['song_id'] = u_df['song_id'].astype(str).str.strip()
                    # Filter for Likes (>=4)
                    u_likes = u_df[u_df['rating'] >= 4]
                    
                    user_pops = []
                    for sid in u_likes['song_id']:
                        if sid in pop_map:
                            val = pop_map[sid]
                            group_pops.append(val)
                            user_pops.append(val)
                    
                    u_avg = np.mean(user_pops) if user_pops else 0
                    short_name = fname.split('/')[-1]
                    print(f"   -> {short_name:<20} Likes: {len(user_pops):<3} Avg Pop: {u_avg:.1f}")
            except Exception as e:
                print(f"   -> Error reading {fname}")
        else:
            print(f"   -> Warning: {fname} not found.")

    if len(group_pops) < 5:
        print("\n   ⚠️ Insufficient data for statistical test.")
        return

    print(f"   -> Combined Group Avg Pop: {np.mean(group_pops):.2f}")

    # 3. Statistical Test
    u_stat, p_val, result_case = manual_mann_whitney_u(group_pops, gen_pops)

    print(f"\n   [Mann-Whitney U Test Results]")
    print(f"   U-Statistic: {u_stat}")
    print(f"   P-Value:     {p_val:.5f}")
    print(f"   Conclusion:  {result_case}")
    print("=" * 60)
    
if __name__ == "__main__":
    main()
