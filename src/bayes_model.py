import pandas as pd

def p5_given_feature(df, feature, laplace=1):
    """
    Laplace-smoothed P(5 | F=f)
    Formula:
    
    For each f:
        count_F = N(F=f)
        count_5_and_F = N(5 ∧ F=f)
        P(5|F=f) = (count_5_and_F + laplace) / (count_F + 2*laplace)
    """

    results = {}
    for f_value in df[feature].unique():

        subset = df[df[feature] == f_value]

        count_F = len(subset)                                  # N(F=f)
        count_5_and_F = (subset["rating"] == 5).sum()          # N(5 ∧ F=f)

        # Laplace-smoothed conditional
        prob = (count_5_and_F + laplace) / (count_F + 3 * laplace)

        results[f_value] = prob

    return dict(sorted(results.items(), key=lambda x: x[1], reverse=True))


def bayes_inverse(df, feature, laplace=1):
    """
    Bayes rule (Laplace-smoothed):

    P(F=f | 5) = [ P(5|F=f) * P(F=f) ] / P(5)
    """

    total = len(df)
    N5 = (df["rating"] == 5).sum()

    P5 = N5 / total                                              # P(5)

    # P(F)
    PF = df[feature].value_counts(normalize=True).to_dict()

    # P(5|F=f) with Laplace
    P5_given_F = p5_given_feature(df, feature, laplace)

    results = {}

    for f_value in P5_given_F:

        numerator = P5_given_F[f_value] * PF.get(f_value, 0)
        denominator = P5 if P5 > 0 else 1e-12                  # avoid div by zero

        results[f_value] = numerator / denominator

    return dict(sorted(results.items(), key=lambda x: x[1], reverse=True))


def p5_given_two_features(df, f1, f2, laplace=1):
    """
    Laplace-smoothed:

    P(5 | f1, f2) = (N(5 ∧ f1 ∧ f2) + laplace) / (N(f1 ∧ f2) + 2*laplace)
    """
    results = {}
    unique_pairs = df[[f1, f2]].drop_duplicates().values
    for v1, v2 in unique_pairs:
        subset = df[(df[f1] == v1) & (df[f2] == v2)]
        count_pair = len(subset)
        count_5_pair = (subset["rating"] == 5).sum()
        prob = (count_5_pair + laplace) / (count_pair + 3 * laplace)
        results[(v1, v2)] = prob

    return dict(sorted(results.items(), key=lambda x: x[1], reverse=True))

