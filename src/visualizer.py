import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

def plot_Tu_distribution(tu_data,x_vals, y_geom, y_bgeo,p_geom,alpha_hat,beta_hat, title="Time to 5★ Distribution: Geometric vs Beta-Geometric"):
    plt.figure(figsize=(12,6))
    # 1. true data histogram
    bins = np.arange(1, tu_data.max() + 2) - 0.5
    sns.histplot(tu_data, bins=bins, kde=False, stat="density", color="skyblue", label='True Data (Tu)')
    # 2. Geometric Model Line
    plt.plot(x_vals, y_geom, 'r--', linewidth=2, label=f'Geometric (p={p_geom:.3f})')
    # 3. Beta-Geometric Model Line
    plt.plot(x_vals, y_bgeo, 'b-', linewidth=2, label=f'Beta-Geometric (α={alpha_hat:.2f}, β={beta_hat:.2f})')
    plt.title(title)
    plt.xlabel("Number of Songs until First 5★")
    plt.ylabel("Density")
    plt.xticks(range(1, int(tu_data.max()) + 1))
    plt.tight_layout()
    plt.legend()
    plt.show()

def plot_distribution(df, col, title=""):
    plt.figure(figsize=(12,5))
    sns.countplot(data=df, x=col, order=df[col].value_counts().index)
    plt.title(title)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()
    

def plot_top_categories(df, col, top=20, title=""):
    plt.figure(figsize=(12,5))
    top_values = df[col].value_counts().head(top)
    sns.barplot(x=top_values.index, y=top_values.values)
    plt.title(title)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

def plot_probability(series, title=""):
    plt.figure(figsize=(12,5))
    series.plot(kind="bar")
    plt.title(title)
    plt.ylabel("Probability")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

def plot_hist(df, col, bins=20, title=""):
    plt.figure(figsize=(12,5))
    sns.histplot(df[col], bins=bins, kde=True)
    plt.title(title)
    plt.tight_layout()
    plt.show()

def plot_correlation_heatmap(df, title=""):
    plt.figure(figsize=(8,6))
    sns.heatmap(df.corr(), annot=True, cmap="coolwarm")
    plt.title(title)
    plt.tight_layout()
    plt.show()

def plot_joint_scatter(df, x, y, title=""):
    plt.figure(figsize=(7,6))
    sns.scatterplot(data=df, x=x, y=y)
    plt.title(title)
    plt.show()
