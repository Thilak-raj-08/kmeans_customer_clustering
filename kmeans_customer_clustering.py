import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

data = pd.read_csv("customer_clustering_data.csv")

features = [
    "Annual_Income",
    "Spending_Score"
]

X = data[features]

print("Selected features:")
print(X.head())

print("\nFeature ranges:")
print(X.agg(["min", "max"]))

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

data["Cluster"] = kmeans.fit_predict(X_scaled)

print("\nFirst ten customers with cluster labels:")
print(data.head(10))

print("\nCluster counts:")
print(data["Cluster"].value_counts().sort_index())

print("\nScaled cluster centroids:")
print(kmeans.cluster_centers_)

plt.figure(figsize=(8, 6))

plt.scatter(
    X_scaled[:, 0],
    X_scaled[:, 1],
    c=data["Cluster"],
    cmap="viridis",
    alpha=0.7
)

plt.scatter(
    kmeans.cluster_centers_[:, 0],
    kmeans.cluster_centers_[:, 1],
    color="red",
    marker="X",
    s=200,
    label="Centroids"
)

plt.title("Customer Clusters using K-Means")
plt.xlabel("Scaled Annual Income")
plt.ylabel("Scaled Spending Score")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

data.to_csv("customer_clusters_labeled.csv", index=False)

print("\nSaved to: customer_clusters_labeled.csv")