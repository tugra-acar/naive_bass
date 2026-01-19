# Part 3: Recommender Design

"""
Part 3: Recommender Design

Design and implement two different recommendation algorithms for the music system.
"""

import pandas as pd
import numpy as np
from recommender import query

def main():
    test_ratings = [
        {'song':"Breaking Me",'rating':4, 'spotify_id':"3H7ihDc1dqLriiWXwsc2po"},
        {'song':"Try",'rating':2, 'spotify_id':"1jF7IL57ayN4Ity3jQqGu0"},
        {'song':"21 Questions",'rating':1, 'spotify_id':"70FCugJxa7XW04Np6iYJdI"},
        {'song':"Bruises",'rating':2, 'spotify_id':"4Of7rzpRpV1mWRbhp5rAqG"},
        {'song':"If I Can't Have You",'rating':2, 'spotify_id':"6LsAAHotRLMOHfCsSfYCsz"},
        {'song':"Savage Love (Laxed - Siren Beat)",'rating':3, 'spotify_id':"1xQ6trAsedVPCdbtDAmk0c"}
    ]
    recommendations = query(test_ratings ,5)
    print("\nRecommended Tracks:(Personalized Model)")
    print( recommendations )
    recommendations = query([], 5)
    print("\nRecommended Tracks:(Popular Model)")
    print( recommendations )
if __name__ == "__main__":
    main()
