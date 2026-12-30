"""K-Means clustering demo with synthetic data and evaluation."""

import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from sklearn.metrics import silhouette_score


def main():
    samples, _ = make_blobs(
        n_samples=400,
        centers=4,
        cluster_std=0.6,
        random_state=42,
    )

    model = KMeans(
        n_clusters=4,
        init="k-means++",
        n_init=15,
        max_iter=300,
        random_state=42,
    )
    assignments = model.fit_predict(samples)
    centers = model.cluster_centers_

    print("K-Means clustering results")
    print(f"Samples: {len(samples)}")
    print(f"Clusters: {model.n_clusters}")
    print(f"Inertia: {model.inertia_:.3f}")
    print(f"Silhouette score: {silhouette_score(samples, assignments):.3f}")

    figure, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].scatter(samples[:, 0], samples[:, 1], s=35, alpha=0.7)
    axes[0].set_title("Original data")
    axes[0].set_xlabel("Feature 1")
    axes[0].set_ylabel("Feature 2")
    axes[0].grid(alpha=0.3)

    axes[1].scatter(
        samples[:, 0],
        samples[:, 1],
        c=assignments,
        cmap="viridis",
        s=40,
        alpha=0.8,
    )
    axes[1].scatter(
        centers[:, 0],
        centers[:, 1],
        marker="P",
        color="red",
        edgecolors="black",
        s=220,
        label="Centroids",
    )
    axes[1].set_title("K-Means clusters")
    axes[1].set_xlabel("Feature 1")
    axes[1].set_ylabel("Feature 2")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    figure.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
