import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from scipy.cluster.hierarchy import dendrogram, linkage, fcluster
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from PIL import Image
from matplotlib.image import imread
import os 

os.chdir(r"C:\Users\MC\Desktop\python\my_AIP_Ass")


img = imread("breast_cancer.png")
img_dim = img.shape

plt.figure(figsize=(8, 6))
plt.imshow(img)
plt.axis('off')  
plt.show()

def kmeans_image_clustering(image_path, k_values):
    image = Image.open(image_path)
    img_np = np.array(image) / 255
    pixel_matrix = img_np.reshape(-1, 3)
    fig, axs = plt.subplots(2, 3, figsize=(12, 7))
    axs = axs.ravel()

    for i, k in enumerate(k_values):
        kmeans = KMeans(n_clusters=k, random_state=0).fit(pixel_matrix)
        compressed_pixel_matrix = kmeans.cluster_centers_[kmeans.labels_]
        compressed_img = compressed_pixel_matrix.reshape(img_np.shape)

        
        axs[i].imshow(compressed_img)
        axs[i].set_title(f'k={k}')
        axs[i].axis('off')

    plt.tight_layout()
    plt.show()

image_path = 'breast_cancer.png'
k_values = [2, 5, 10, 30, 100]

kmeans_image_clustering(image_path, k_values)


cancer= pd.read_csv('BCGENES.csv').iloc[:,1:]

true_labels = cancer['PAM50 mRNA']
cancer_data = cancer.drop(columns=['PAM50 mRNA'])


scaler=StandardScaler()
cancer_scaled=scaler.fit_transform(cancer_data)


pca=PCA()
cancer_pca=pca.fit_transform(cancer_scaled)

plt.figure(figsize=(8, 6))
for label in np.unique(true_labels):
    plt.scatter(cancer_pca[true_labels == label, 0], cancer_pca[true_labels == label, 1], label=label)
plt.xlabel('Principal Component 1')
plt.ylabel('Principal Component 2')
plt.title('PCA Scatter Plot')
plt.legend()
plt.show()

plt.figure(figsize=(8, 5))
plt.plot(np.cumsum(pca.explained_variance_ratio_))
plt.xlabel('Number of Principal Components')
plt.ylabel('Cumulative Explained Variance')
plt.title('Cumulative Variance Explained by PCA Components')
plt.grid(True)
plt.show()

plt.figure(figsize=(8, 5))
plt.bar(range(1, len(pca.explained_variance_ratio_) + 1), pca.explained_variance_ratio_)
plt.xlabel('Principal Component')
plt.ylabel('Variance Explained')
plt.title('Scree Plot of PCA Components')
plt.show()


pca = PCA().fit(cancer_scaled)

threshold = 0.95
cumulative_variance = np.cumsum(pca.explained_variance_ratio_)
num_components = np.argmax(cumulative_variance >= threshold) + 1

num_components_preserved = num_components
variance_explained = cumulative_variance[num_components-1]
num_components_preserved, variance_explained
num_top_components = 5  
loadings = pca.components_

feature_names = cancer_data.columns

for i in range(num_top_components):
    component_loadings = loadings[i]
    sorted_idx = np.argsort(np.abs(component_loadings))[::-1]
    top_features = feature_names[sorted_idx[:num_components_preserved]]
    print(f"Principal Component {i+1} has top contributing features: {top_features.values}")


bc_genes_df = pd.read_csv('BCGENES.csv')

X = bc_genes_df.drop(['Unnamed: 0', 'PAM50 mRNA'], axis=1)

linkage_methods = ['complete', 'single', 'average']
cluster_trees = {}

for method in linkage_methods:
    Z = linkage(X, method=method)
    cluster_trees[method] = Z

plt.figure(figsize=(12, 7))

for i, method in enumerate(linkage_methods):
    plt.subplot(3, 1, i+1)
    dendrogram(cluster_trees[method], truncate_mode='lastp', p=12, leaf_rotation=45., leaf_font_size=10., show_contracted=True)
    plt.title(f'Hierarchical Clustering Dendrogram ({method} linkage)')
    plt.xlabel('Sample index')
    plt.ylabel('Distance')
plt.tight_layout()
plt.show()


cluster_labels = {}
cutoff = 4  

for method in linkage_methods:
    cluster_labels[method] = fcluster(cluster_trees[method], t=cutoff, criterion='maxclust')

confusion_tables = {}

for method in linkage_methods:
    confusion_tables[method] = pd.crosstab(index=bc_genes_df['PAM50 mRNA'], columns=cluster_labels[method], rownames=['True Label'], colnames=[f'Cluster ({method})'])
for method in linkage_methods:
    print(f"Confusion Table for {method} Linkage Method:")
    print(confusion_tables[method])
    print("\n")
