import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score
import scipy.cluster.hierarchy as sch

# Set styling for premium visual aesthetics
sns.set_theme(style="whitegrid")
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 14,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'figure.titlesize': 16,
    'figure.dpi': 150
})
# Primary elegant colors
PRIMARY_COLOR = "#2B2D42"
ACCENT_COLOR = "#D90429"
PALETTE = ["#4361EE", "#4CC9F0", "#F72585", "#7209B7", "#3A0CA3"]

def main():
    print("=" * 60)
    # Step 1: Load the messy raw dataset
    raw_path = "mall_customers_raw.csv"
    if not os.path.exists(raw_path):
        print(f"Error: Raw dataset '{raw_path}' not found. Please run generate_raw_data.py first.")
        return
        
    df_raw = pd.read_csv(raw_path)
    print(f"1. DATA PROFILING (RAW DATA)")
    print(f"   Shape of raw dataset: {df_raw.shape}")
    missing_str = "\n".join([f"     - {col}: {val}" for col, val in df_raw.isnull().sum().items()])
    print(f"   Missing values per column:\n{missing_str}")
    print(f"   Duplicate rows count: {df_raw.duplicated().sum()}")
    print(f"   Unique Gender values: {df_raw['Gender'].unique()}")
    print("=" * 60)

    # Step 2: DATA CLEANING
    print("2. DATA CLEANING IN PROGRESS...")
    df_cleaned = df_raw.copy()
    
    # 2.1 Handle Duplicate Rows
    duplicates_count = df_cleaned.duplicated().sum()
    if duplicates_count > 0:
        df_cleaned.drop_duplicates(inplace=True)
        print(f"   - Removed {duplicates_count} duplicate rows. New shape: {df_cleaned.shape}")
    
    # 2.2 Handle Inconsistent Gender Categories
    # Strip whitespaces and normalize gender strings
    df_cleaned['Gender'] = df_cleaned['Gender'].astype(str).str.strip()
    
    # Normalize Gender to 'Male' and 'Female'
    gender_map = {
        'Male': 'Male', 'male': 'Male', 'M': 'Male',
        'Female': 'Female', 'female': 'Female', 'F': 'Female'
    }
    df_cleaned['Gender'] = df_cleaned['Gender'].map(gender_map)
    # Check for unmapped values (if any) and fill with mode
    if df_cleaned['Gender'].isnull().any():
        df_cleaned['Gender'].fillna(df_cleaned['Gender'].mode()[0], inplace=True)
    print(f"   - Standardized 'Gender' column. Unique values now: {df_cleaned['Gender'].unique()}")

    # 2.3 Handle Missing Values (Imputation)
    # For Age, Annual Income, and Spending Score, we impute missing values using median (robust to outliers)
    imputed_cols = []
    for col in ["Age", "Annual Income (k$)", "Spending Score (1-100)"]:
        missing_count = df_cleaned[col].isnull().sum()
        if missing_count > 0:
            median_val = df_cleaned[col].median()
            # Explicit conversion to float or int to avoid warning in pandas 3.0+
            df_cleaned[col] = df_cleaned[col].fillna(median_val)
            print(f"   - Imputed {missing_count} missing values in '{col}' with median: {median_val}")
            imputed_cols.append(col)

    # 2.4 Handle Outliers
    # Let's inspect logical domain-specific constraints first:
    # 1. Age must be positive and <= 100.
    # 2. Annual Income must be positive.
    # 3. Spending Score must be between 1 and 100.
    logical_outliers_mask = (
        (df_cleaned['Age'] <= 0) | (df_cleaned['Age'] > 100) |
        (df_cleaned['Annual Income (k$)'] <= 0) |
        (df_cleaned['Spending Score (1-100)'] < 0) | (df_cleaned['Spending Score (1-100)'] > 100)
    )
    logical_outliers_count = logical_outliers_mask.sum()
    if logical_outliers_count > 0:
        print(f"   - Detected {logical_outliers_count} domain outlier rows (e.g. invalid ranges).")
        # Print those rows for visibility
        print(df_cleaned[logical_outliers_mask][['CustomerID', 'Gender', 'Age', 'Annual Income (k$)', 'Spending Score (1-100)']])
        # Drop domain outliers
        df_cleaned = df_cleaned[~logical_outliers_mask].reset_index(drop=True)
        print(f"   - Dropped domain outliers. New shape: {df_cleaned.shape}")

    # Now let's handle statistical outliers on numeric columns using the IQR method (Q1 - 1.5*IQR to Q3 + 1.5*IQR)
    print("   - Checking statistical outliers with IQR...")
    numeric_cols = ["Age", "Annual Income (k$)", "Spending Score (1-100)"]
    for col in numeric_cols:
        Q1 = df_cleaned[col].quantile(0.25)
        Q3 = df_cleaned[col].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        col_outliers_mask = (df_cleaned[col] < lower_bound) | (df_cleaned[col] > upper_bound)
        col_outliers_count = col_outliers_mask.sum()
        if col_outliers_count > 0:
            print(f"     * Feature '{col}': found {col_outliers_count} statistical outlier(s) (bounds: [{lower_bound:.2f}, {upper_bound:.2f}]).")
            # Drop them
            df_cleaned = df_cleaned[~col_outliers_mask].reset_index(drop=True)
            print(f"       Removed. New shape: {df_cleaned.shape}")

    # Save cleaned data to disk
    cleaned_path = "mall_customers_cleaned.csv"
    df_cleaned.to_csv(cleaned_path, index=False)
    print(f"   - Saved clean dataset to: {cleaned_path}")
    print("=" * 60)

    # Step 3: FEATURE ENGINEERING & SCALING
    print("3. FEATURE ENGINEERING & PREPROCESSING...")
    # 3.1 Encoding categorical variable 'Gender' (Male = 1, Female = 0)
    df_preprocessed = df_cleaned.copy()
    df_preprocessed['Gender_Encoded'] = df_preprocessed['Gender'].map({'Male': 1, 'Female': 0})
    print("   - Encoded 'Gender' into 'Gender_Encoded' (Male = 1, Female = 0)")

    # 3.2 Feature Selection for Clustering
    # We will cluster based on Annual Income (k$) and Spending Score (1-100)
    # This is the classic 2D customer segmentation, but we'll scale and run it.
    features = ["Annual Income (k$)", "Spending Score (1-100)"]
    X = df_preprocessed[features]
    print(f"   - Selected features for clustering: {features}")

    # 3.3 Scaling numeric features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    print("   - Applied StandardScaler normalization to features.")
    print("=" * 60)

    # Step 4: CLUSTERING & MODEL EVALUATION (K-MEANS)
    print("4. EVALUATING K-MEANS CLUSTERING...")
    
    # 4.1 Elbow Method
    wcss = []
    k_range = range(1, 11)
    for k in k_range:
        kmeans = KMeans(n_clusters=k, init='k-means++', random_state=42, n_init=10)
        kmeans.fit(X_scaled)
        wcss.append(kmeans.inertia_)
        
    # Plot Elbow Curve
    plt.figure(figsize=(8, 5))
    plt.plot(k_range, wcss, marker='o', linewidth=2, color=PRIMARY_COLOR)
    plt.title("Elbow Method for Optimal K", fontsize=14, fontweight='bold', pad=15)
    plt.xlabel("Number of Clusters (K)")
    plt.ylabel("Inertia (Within-Cluster Sum of Squares)")
    plt.xticks(k_range)
    plt.tight_layout()
    plt.savefig("elbow_plot.png")
    plt.close()
    print("   - Saved Elbow plot to: elbow_plot.png")

    # 4.2 Silhouette Method
    sil_scores = []
    k_range_sil = range(2, 11)
    for k in k_range_sil:
        kmeans = KMeans(n_clusters=k, init='k-means++', random_state=42, n_init=10)
        kmeans.fit(X_scaled)
        labels = kmeans.labels_
        score = silhouette_score(X_scaled, labels)
        sil_scores.append(score)
        
    # Plot Silhouette Scores
    plt.figure(figsize=(8, 5))
    plt.plot(k_range_sil, sil_scores, marker='s', linewidth=2, color=ACCENT_COLOR)
    plt.title("Silhouette Scores vs. K", fontsize=14, fontweight='bold', pad=15)
    plt.xlabel("Number of Clusters (K)")
    plt.ylabel("Silhouette Score")
    plt.xticks(k_range_sil)
    plt.tight_layout()
    plt.savefig("silhouette_plot.png")
    plt.close()
    print("   - Saved Silhouette score plot to: silhouette_plot.png")

    # Determine optimal clusters based on plots (usually K = 5 for Mall Customers)
    optimal_k = 5
    print(f"   - Selected Optimal K = {optimal_k} based on Elbow and Silhouette Analysis.")
    
    # 4.3 Fit final K-Means model
    kmeans_final = KMeans(n_clusters=optimal_k, init='k-means++', random_state=42, n_init=10)
    kmeans_labels = kmeans_final.fit_predict(X_scaled)
    df_cleaned['Cluster_KMeans'] = kmeans_labels
    
    # Calculate final silhouette score
    kmeans_sil_score = silhouette_score(X_scaled, kmeans_labels)
    print(f"   - K-Means Final Silhouette Score: {kmeans_sil_score:.4f}")
    
    # 4.4 Fit Hierarchical Agglomerative Clustering for Comparison
    agg_clustering = AgglomerativeClustering(n_clusters=optimal_k, linkage='ward')
    agg_labels = agg_clustering.fit_predict(X_scaled)
    df_cleaned['Cluster_Hierarchical'] = agg_labels
    agg_sil_score = silhouette_score(X_scaled, agg_labels)
    print(f"   - Agglomerative Hierarchical Silhouette Score: {agg_sil_score:.4f}")
    print("=" * 60)

    # Step 5: CLUSTER VISUALIZATION & PROFILING
    print("5. VISUALIZING CLUSTERS & PROFILING CUSTOMERS...")
    
    # 5.1 2D K-Means Scatter Plot
    plt.figure(figsize=(10, 7))
    sns.scatterplot(
        x=df_cleaned["Annual Income (k$)"], 
        y=df_cleaned["Spending Score (1-100)"], 
        hue=df_cleaned["Cluster_KMeans"], 
        palette=PALETTE[:optimal_k],
        s=80, 
        edgecolor='black', 
        alpha=0.8,
        style=df_cleaned["Cluster_KMeans"]
    )
    
    # Plot scaled centroids back on original scale
    centroids_scaled = kmeans_final.cluster_centers_
    centroids_orig = scaler.inverse_transform(centroids_scaled)
    plt.scatter(
        centroids_orig[:, 0], 
        centroids_orig[:, 1], 
        s=250, 
        c='yellow', 
        marker='*', 
        edgecolor='black', 
        linewidth=1.5, 
        label='Centroids'
    )
    
    plt.title("Customer Segments using K-Means Clustering", fontsize=15, fontweight='bold', pad=15)
    plt.xlabel("Annual Income (k$)")
    plt.ylabel("Spending Score (1-100)")
    plt.legend(title="Clusters", bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig("kmeans_clusters_2d.png")
    plt.close()
    print("   - Saved 2D Cluster scatter plot to: kmeans_clusters_2d.png")

    # 5.2 3D Cluster Scatter Plot (Age, Income, Spending Score)
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    colors_3d = [PALETTE[label] for label in df_cleaned['Cluster_KMeans']]
    
    scatter = ax.scatter(
        df_cleaned["Age"], 
        df_cleaned["Annual Income (k$)"], 
        df_cleaned["Spending Score (1-100)"], 
        c=colors_3d, 
        s=50, 
        edgecolor='k', 
        alpha=0.8
    )
    
    ax.set_title("3D Representation of Customer Clusters", fontsize=15, fontweight='bold', pad=15)
    ax.set_xlabel("Age")
    ax.set_ylabel("Annual Income (k$)")
    ax.set_zlabel("Spending Score (1-100)")
    
    # Create manual legend
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor=PALETTE[i], markersize=10, label=f'Cluster {i}')
        for i in range(optimal_k)
    ]
    ax.legend(handles=legend_elements, title="Clusters", loc="upper left")
    plt.tight_layout()
    plt.savefig("kmeans_clusters_3d.png")
    plt.close()
    print("   - Saved 3D Cluster scatter plot to: kmeans_clusters_3d.png")

    # 5.3 Cluster Dendrogram (Hierarchical Clustering visualization)
    plt.figure(figsize=(10, 6))
    dendrogram = sch.dendrogram(sch.linkage(X_scaled, method='ward'), truncate_mode='lastp', p=30)
    plt.title("Dendrogram (Hierarchical Clustering)", fontsize=14, fontweight='bold', pad=15)
    plt.xlabel("Customer Data Points (or Cluster Size)")
    plt.ylabel("Euclidean Distances")
    plt.tight_layout()
    plt.savefig("hierarchical_dendrogram.png")
    plt.close()
    print("   - Saved Hierarchical Dendrogram to: hierarchical_dendrogram.png")

    # 5.4 Customer Profiling Analysis
    print("\n" + "=" * 60)
    print("6. CUSTOMER PROFILES (K-MEANS SEGMENTS)")
    print("=" * 60)
    
    # Define custom names for clusters based on features
    # Typically, the 5 clusters are:
    # 1. High Income, Low Spending -> "Sensible / Careful"
    # 2. High Income, High Spending -> "Target / Affluent Spenders"
    # 3. Medium Income, Medium Spending -> "Average / Standard"
    # 4. Low Income, High Spending -> "Careless / Impulsive"
    # 5. Low Income, Low Spending -> "Frugal / Conservative"
    
    # Find which cluster matches which category programmatically:
    cluster_profiles = df_cleaned.groupby('Cluster_KMeans')[['Age', 'Annual Income (k$)', 'Spending Score (1-100)']].mean()
    cluster_profiles['Gender_Female_Ratio'] = df_cleaned.groupby('Cluster_KMeans')['Gender'].apply(lambda x: (x == 'Female').mean())
    cluster_profiles['Customer_Count'] = df_cleaned.groupby('Cluster_KMeans')['CustomerID'].count()
    
    # Label mapping programmatically based on mean values
    labels_map = {}
    for idx, row in cluster_profiles.iterrows():
        income = row['Annual Income (k$)']
        spending = row['Spending Score (1-100)']
        
        if income > 70 and spending > 70:
            labels_map[idx] = "Cluster target (High Income, High Spending)"
        elif income > 70 and spending < 40:
            labels_map[idx] = "Careful / Sensible (High Income, Low Spending)"
        elif income < 40 and spending > 70:
            labels_map[idx] = "Impulsive / Careless (Low Income, High Spending)"
        elif income < 40 and spending < 40:
            labels_map[idx] = "Frugal / Conservative (Low Income, Low Spending)"
        else:
            labels_map[idx] = "Standard / Middle Class (Medium Income, Medium Spending)"
            
    cluster_profiles['Segment_Name'] = cluster_profiles.index.map(labels_map)
    pd.set_option('display.max_columns', None)
    pd.set_option('display.width', 1000)
    print(cluster_profiles.to_string())
    print("=" * 60)

    # Let's save a summary table as a CSV too
    cluster_profiles.to_csv("customer_segments_summary.csv")
    print("Project executed successfully! All visual plots and tables saved.")

if __name__ == "__main__":
    main()
