# Niave Bass Music Recommender and Analyzer Algorithm ♪  
## Bayesian & Vector-Based Music Recommendation Engine

This repository contains an academic **music recommendation system** developed using
**Naive Bayes probability modeling**, **vector similarity**, and
**Monte Carlo evaluation techniques**.  
The project is structured into modular analysis stages and a final recommendation engine,
making it suitable for experimentation, evaluation, and integration with the **Tune Duel** framework.

---

## Installation

### Environment
- Python
- Required libraries:
  - `pandas`
  - `numpy`
  - `matplotlib`
  - `seaborn`
  - `tqdm`
### Dependencies
Install all required packages via:
```bash
pip install pandas numpy matplotlib seaborn tqdm
```

---

## Dataset Description

### `data/tracks.csv`
Contains song metadata and audio/mood features.

Important fields include:
- Identifiers: `track_id`, `track_name`
- Popularity & meta: `track_popularity`, `duration_ms`, `explicit`,
  `available_markets_count`, `album_release_year`
- Mood & audio features:
  - `ab_danceability_value`
  - `ab_mood_acoustic_value`
  - `ab_mood_aggressive_value`
  - `ab_mood_electronic_value`
  - `ab_mood_happy_value`
  - `ab_mood_party_value`
  - `ab_mood_relaxed_value`
  - `ab_mood_sad_value`
- Genre & style:
  - `ab_timbre_value`
  - `ab_voice_instrumental_value`
  - `ab_gender_value`
  - `ab_genre_dortmund_value`
  - `ab_genre_rosamerica_value`

---

### `data/ratings.csv`
Contains user interaction data:
- `user_id`
- `round_idx`
- `song_id`
- `track_name`
- `rating` (1–5 stars)

---

### `data/user_ratings.csv`
User-specific rating samples used in **Part 2** for probabilistic modeling.

---

## Source Code Overview (`src/`)

The `src/` directory contains all core logic and experiments.

```
src/
├─ part1.py          # Bayesian conditional probability analysis
├─ part2.py          # User behavior modeling (Geometric / Beta-Geometric)
├─ part3.py          # Recommender design placeholder - in the recommender.py
├─ part4.py          # Monte Carlo evaluation
├─ recommender.py    # Final Tune Duel recommendation engine
├─ data_loader       # Data loading & preprocessing utilities
├─ bayes_model       # Bayesian probability helpers
├─ analysis_utils    # Statistical analysis helpers
└─ visualizer        # Plotting & visualization tools
```

> Helper modules are implemented as Python modules without `.py` extensions.

---

## Analysis Stages

### Part 1 — Bayesian Rating Analysis
Computes conditional probabilities such as:
- Probability of receiving a 5★ rating given a feature
- Rating distributions across features

Run:
```bash
python src/part1.py
```

---

### Part 2 — User Rating Dynamics
Models how many tracks a user consumes before assigning a 5★ rating using:
- Geometric distribution
- Beta-Geometric distribution

Includes visual comparisons and likelihood analysis.

Run:
```bash
python src/part2.py
```

---

### Part 3 — Recommender Design
Template file reserved for experimental recommender extensions.

Run:
```bash
python src/part3.py
```

---

### Part 4 — Monte Carlo Evaluation
Evaluates recommender performance through repeated randomized simulations. 
Creates bot users via selecting a random songs.
Uses recommender and evaluates with a linear similarity score.

Run:
```bash
python src/part4.py
```

---

## Recommendation Engine (`recommender.py`)

The final recommender is implemented in `src/recommender.py` and is designed
for direct use in the Tune Duel environment.

### Methodology
- Feature vectorization of tracks (mood, genre, metadata)
- Bayesian quality scoring with Laplace smoothing
- User profile vector construction from rated songs
- Dot-product similarity ranking
- Exploration via controlled stochastic noise
- Fallback to popularity-based ranking if person is more 'adventeurous'

---


## Project Summary

- Bayesian + content-based music recommendation system
- Modular experimental design
- Monte Carlo validation
- Tune Duel compatible
- Academic & research-oriented implementation

