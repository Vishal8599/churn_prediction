import matplotlib.pyplot as plt
import seaborn as sns


def plot_correlation(df):
    plt.figure(figsize=(10, 8))
    sns.heatmap(df.corr(), annot=False, cmap='coolwarm')
    plt.savefig("outputs/plots.png")
    plt.close()