import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_selection import mutual_info_classif

df = pd.read_csv('train3.csv')

# 1. Pearson Correlation Heatmap
def plot_pearson_heatmap():
    plt.figure(figsize=(12, 10))
    correlation_matrix = df.corr(numeric_only=True)
    sns.heatmap(correlation_matrix, cmap='coolwarm', center=0, square=True)
    plt.title('Pearson Correlation Heatmap')
    plt.tight_layout()
    plt.savefig('01_pearson_correlation_heatmap.png', dpi=300, bbox_inches='tight')
    plt.show()

# 2. Annotated Correlation Matrix
def plot_annotated_correlation():
    plt.figure(figsize=(14, 12))
    correlation_matrix = df.corr(numeric_only=True)
    sns.heatmap(correlation_matrix, annot=True, fmt='.2f', cmap='RdBu_r', 
                center=0, square=True, linewidths=0.5, cbar_kws={'shrink': 0.8})
    plt.title('Annotated Correlation Matrix')
    plt.tight_layout()
    plt.savefig('02_annotated_correlation_matrix.png', dpi=300, bbox_inches='tight')
    plt.show()

# 3. Pairplot
def plot_pairplot():
    # Select only numeric columns for pairplot
    numeric_df = df.select_dtypes(include=[np.number])
    
    # If too many columns, select a subset
    if numeric_df.shape[1] > 8:
        numeric_df = numeric_df.iloc[:, :8]
    
    pairplot = sns.pairplot(numeric_df, diag_kind='hist', plot_kws={'alpha': 0.6})
    pairplot.fig.suptitle('Pairplot of Numeric Features', y=1.00)
    plt.tight_layout()
    plt.savefig('03_pairplot.png', dpi=300, bbox_inches='tight')
    plt.show()

# 4. Clustered Heatmap
def plot_clustered_heatmap():
    plt.figure(figsize=(14, 12))
    correlation_matrix = df.corr(numeric_only=True)
    
    # Compute linkage for clustering
    linkage_matrix = linkage(correlation_matrix.values.flatten().reshape(-1, 1), method='ward')
    
    sns.clustermap(correlation_matrix, cmap='coolwarm', center=0, 
                   figsize=(14, 12), cbar_kws={'shrink': 0.8},
                   method='ward', metric='euclidean')
    plt.suptitle('Clustered Correlation Heatmap', y=1.00)
    plt.tight_layout()
    plt.savefig('04_clustered_heatmap.png', dpi=300, bbox_inches='tight')
    plt.show()

# 5. Mutual Information Heatmap
def plot_mutual_information_heatmap():
    plt.figure(figsize=(12, 10))
    
    # Encode categorical variables if any
    df_encoded = df.copy()
    for col in df_encoded.columns:
        if df_encoded[col].dtype == 'object':
            le = LabelEncoder()
            df_encoded[col] = le.fit_transform(df_encoded[col].astype(str))
    
    numeric_df = df_encoded.select_dtypes(include=[np.number])
    
    # Calculate mutual information matrix
    mi_matrix = np.zeros((numeric_df.shape[1], numeric_df.shape[1]))
    for i, col1 in enumerate(numeric_df.columns):
        for j, col2 in enumerate(numeric_df.columns):
            if i == j:
                mi_matrix[i, j] = 1.0
            else:
                mi = mutual_info_classif(numeric_df[[col2]].values, numeric_df[col1], random_state=42)
                mi_matrix[i, j] = mi[0]
    
    mi_df = pd.DataFrame(mi_matrix, index=numeric_df.columns, columns=numeric_df.columns)
    sns.heatmap(mi_df, annot=True, fmt='.2f', cmap='YlOrRd', square=True, cbar_kws={'shrink': 0.8})
    plt.title('Mutual Information Heatmap')
    plt.tight_layout()
    plt.savefig('05_mutual_information_heatmap.png', dpi=300, bbox_inches='tight')
    plt.show()

# Run all visualizations
if __name__ == '__main__':
    plot_pearson_heatmap()
    plot_annotated_correlation()


    print("All visualizations completed! Images saved as PNG files.")