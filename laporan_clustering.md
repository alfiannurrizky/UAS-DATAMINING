# LAPORAN PROYEK AKHIR: DATA PREPROCESSING DAN UNSUPERVISED LEARNING (CLUSTERING)

* **Mata Kuliah:** Data Mining (Ujian Akhir Semester - UAS)
* **Topik Proyek:** Segmentasi Pelanggan Menggunakan Algoritma K-Means & Hierarchical Clustering
* **Dataset:** Mall Customer Segmentation Dataset (Simulasi Raw/Mentah)
* **File Source Code:** `clustering_project.py` dan `clustering_project.ipynb`

---

## 1. 📌 Latar Belakang & Deskripsi Dataset

Segmentasi pelanggan (Customer Segmentation) adalah salah satu penerapan terpenting dari analisis data dalam bisnis ritel dan pemasaran. Dengan mengelompokkan pelanggan ke dalam kelompok-kelompok yang memiliki karakteristik serupa, perusahaan dapat menyesuaikan strategi pemasaran, menyusun penawaran produk yang relevan, serta mengoptimalkan alokasi anggaran promosi.

Dalam proyek ini, digunakan **Mall Customer Segmentation Dataset** yang berisi data profil dasar pelanggan dari sebuah pusat perbelanjaan. Dataset ini telah disimulasikan menjadi data mentah (*raw data*) dengan menambahkan kecacatan data seperti nilai yang hilang (*missing values*), baris duplikat, inkonsistensi penulisan kategori, dan nilai pencilan (*outliers*) guna mendemonstrasikan proses pra-pemrosesan data (*data preprocessing*) secara menyeluruh.

### Struktur Kolom Dataset:
1. `CustomerID`: Identitas unik pelanggan (Numerik).
2. `Gender`: Jenis kelamin pelanggan (Kategorikal: Male/Female).
3. `Age`: Usia pelanggan (Numerik).
4. `Annual Income (k$)`: Pendapatan tahunan pelanggan dalam ribuan dolar (Numerik).
5. `Spending Score (1-100)`: Skor pengeluaran pelanggan yang ditentukan berdasarkan perilaku belanja (Numerik).

---

## 2. 🔍 Data Profiling (Analisis Awal Data Mentah)

Sebelum dilakukan pembersihan, analisis awal menunjukkan karakteristik dataset mentah sebagai berikut:
* **Ukuran Dataset Mentah:** 208 baris dan 5 kolom.
* **Baris Duplikat:** Ditemukan **3 baris duplikat** penuh.
* **Missing Values (Data Hilang):**
  - `Age`: 14 nilai kosong.
  - `Annual Income (k$)`: 11 nilai kosong.
  - `Spending Score (1-100)`: 6 nilai kosong.
* **Inkonsistensi Format (Kolom Gender):** Terdapat 8 variasi penulisan yang berbeda untuk jenis kelamin yang sama, yaitu: `['Female', 'Male', 'F', 'male', 'M', 'female', ' Male ', ' Female ']`.

---

## 3. 🛠️ Tahap Data Cleaning (Pembersihan Data)

Untuk memastikan kualitas data sebelum pemodelan, dilakukan tahapan pembersihan sebagai berikut:

### A. Penanganan Baris Duplikat
Baris yang memiliki nilai identik di semua kolom dideteksi dan dihapus menggunakan fungsi `drop_duplicates()`. Sebanyak **3 baris duplikat dihapus**, menyisakan 205 baris unik.

### B. Standardisasi Format Kategori (Gender)
Variasi penulisan jenis kelamin diseragamkan menjadi hanya dua nilai standar, yaitu **'Male'** dan **'Female'**.
* Whitespace (spasi berlebih di awal/akhir string) dibersihkan menggunakan `.str.strip()`.
* String dipetakan secara eksplisit (misal: 'M', 'male' $\rightarrow$ 'Male' dan 'F', 'female' $\rightarrow$ 'Female').

### C. Imputasi Missing Values
Nilai kosong pada variabel numerik diisi menggunakan nilai **Median** dari masing-masing kolom. Median dipilih karena lebih aman dari pengaruh nilai ekstrem (*outlier*) dibandingkan Mean (rata-rata).
* **Usia (Age)** diimputasi dengan median: **36.0**
* **Pendapatan Tahunan (Annual Income)** diimputasi dengan median: **61.0**
* **Skor Pengeluaran (Spending Score)** diimputasi dengan median: **50.0**

### D. Penanganan Outlier (Pencilan)
Dilakukan menggunakan dua pendekatan:
1. **Domain Constraints (Batasan Logika Bisnis):**
   Ditemukan dan dihapus 3 baris data yang secara logika tidak valid:
   - `CustomerID 901`: Usia bernilai negatif (`-5`) dan Skor Pengeluaran melebihi batas (`150`).
   - `CustomerID 902`: Usia tidak masuk akal (`120`) dan Pendapatan tahunan terlampau ekstrem (`450`).
   - `CustomerID 903`: Pendapatan tahunan bernilai negatif (`-15`) dan Skor Pengeluaran bernilai negatif (`-10`).
   
2. **Statistical Outliers (Metode IQR):**
   Setelah batasan logika diterapkan, dilakukan pengecekan statistik menggunakan metode Interquartile Range (IQR). Pada kolom `Annual Income (k$)`, terdeteksi **2 data pencilan** yang berada di luar batas $[Q1 - 1.5 \times IQR, Q3 + 1.5 \times IQR]$ (Batas atas: $129.88$ k$). Dua baris tersebut kemudian dihapus dari dataset.

> [!NOTE]
> Setelah seluruh tahapan pembersihan selesai, ukuran dataset menjadi **200 baris bersih** yang siap untuk proses analisis dan pemodelan berikutnya.

---

## 4. ⚙️ Preprocessing & Normalisasi Data

Sebelum algoritma clustering dijalankan, dilakukan dua langkah transformasi data:
1. **Label Encoding (Gender):** Mengubah kolom kategorikal `Gender` menjadi numerik `Gender_Encoded` dengan pemetaan: `Male` $\rightarrow 1$ dan `Female` $\rightarrow 0$.
2. **Feature Scaling (Penyetaraan Skala):** Karena `Annual Income (k$)` dan `Spending Score (1-100)` memiliki rentang nilai dan satuan yang berbeda, dilakukan standardisasi menggunakan `StandardScaler` sehingga setiap fitur memiliki rata-rata (*mean*) $= 0$ dan standar deviasi $= 1$. Langkah ini krusial agar perhitungan jarak Euclidean tidak didominasi oleh salah satu fitur dengan angka nominal yang lebih besar.

---

## 5. 📊 Implementasi Clustering & Evaluasi

Dalam proyek ini, fitur yang dipilih untuk pengelompokan pelanggan adalah **Annual Income (k$)** dan **Spending Score (1-100)**. Dua algoritma diterapkan untuk perbandingan: **K-Means Clustering** dan **Hierarchical Agglomerative Clustering**.

### A. Penentuan Jumlah Kluster (K) Optimal
Untuk mendapatkan jumlah kluster terbaik pada K-Means, digunakan dua metode evaluasi:

1. **Metode Elbow (Siku):**
   Inersia (Within-Cluster Sum of Squares / WCSS) dihitung untuk rentang $K \in [1, 10]$. Grafik di bawah menunjukkan penurunan inersia melambat secara drastis setelah titik **K = 5** (membentuk "siku").
   
   ![Elbow Plot](elbow_plot.png)

2. **Metode Silhouette Score:**
   Skor Silhouette dihitung untuk rentang $K \in [2, 10]$ untuk mengukur seberapa baik data terkelompok. Skor tertinggi diperoleh pada **K = 5** dengan nilai **0.5380**.
   
   ![Silhouette Plot](silhouette_plot.png)

### B. Evaluasi Perbandingan Algoritma
Dengan menetapkan jumlah kluster $K = 5$, kita membandingkan performa kedua algoritma:
* **K-Means Clustering:** Silhouette Score = **0.5380**
* **Hierarchical (Agglomerative) Clustering (Ward's Linkage):** Silhouette Score = **0.5371**

> [!TIP]
> Kedua algoritma menunjukkan performa yang sangat mirip dan baik, namun **K-Means** dipilih sebagai model utama karena memiliki skor siluet sedikit lebih tinggi dan komputasi yang lebih efisien untuk analisis segmentasi ini.

---

## 6. 🎨 Visualisasi Hasil Kluster

### 5.1 Plot Kluster 2D (K-Means)
Sebaran 5 kelompok pelanggan berdasarkan Pendapatan Tahunan vs. Skor Pengeluaran. Bintang kuning melambangkan pusat kluster (*centroids*).

![K-Means 2D Clusters](kmeans_clusters_2d.png)

### 5.2 Plot Kluster 3D (Usia, Pendapatan, Skor Pengeluaran)
Visualisasi tiga dimensi yang menyertakan faktor Usia untuk analisis segmentasi yang lebih mendalam.

![K-Means 3D Clusters](kmeans_clusters_3d.png)

### 5.3 Dendrogram (Hierarchical Clustering)
Menggambarkan struktur pengelompokan bertingkat berdasarkan jarak Euclidean antar titik data.

![Hierarchical Dendrogram](hierarchical_dendrogram.png)

---

## 7. 👥 Profiling & Interpretasi Karakteristik Kluster

Berdasarkan nilai rata-rata dari masing-masing kelompok, berikut adalah profil mendalam dari kelima segmen pelanggan yang terbentuk:

| ID Kluster | Rata-rata Usia | Pendapatan (k$) | Skor Pengeluaran (1-100) | Rasio Perempuan | Jumlah Pelanggan | Nama Segmen Pelanggan |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **0** | 41.4 Tahun | 55.0 | 50.7 | 57.8% | 83 Orang | **Standard / Middle Class** (Pendapatan & Pengeluaran Sedang) |
| **1** | 40.6 Tahun | 84.6 | 18.4 | 47.4% | 38 Orang | **Careful / Sensible** (Pendapatan Tinggi, Pengeluaran Rendah) |
| **2** | 33.1 Tahun | 84.8 | 82.3 | 52.6% | 38 Orang | **Cluster Target / Sultan** (Pendapatan Tinggi, Pengeluaran Tinggi) |
| **3** | 48.3 Tahun | 26.9 | 20.5 | 60.0% | 20 Orang | **Frugal / Conservative** (Pendapatan Rendah, Pengeluaran Rendah) |
| **4** | 26.0 Tahun | 25.6 | 78.3 | 66.7% | 21 Orang | **Impulsive / Careless** (Pendapatan Rendah, Pengeluaran Tinggi) |

---

## 8. 💡 Rekomendasi Strategi Bisnis (Actionable Insights)

Berdasarkan karakteristik unik masing-masing segmen, berikut adalah rekomendasi strategi pemasaran yang dapat diterapkan oleh manajemen mall:

### 1. Cluster Target / Sultan (High Income, High Spending)
* **Karakteristik:** Usia relatif muda (rata-rata 33 tahun), berduit banyak, dan sangat konsumtif.
* **Strategi Pemasaran:**
  - Daftarkan ke dalam program loyalitas VIP (*Ultra Exclusive membership*).
  - Tawarkan akses eksklusif terlebih dahulu untuk koleksi produk premium baru (*early bird access*).
  - Adakan promosi bertema gaya hidup mewah (*luxury marketing*) dan layanan prioritas seperti parkir valet gratis.

### 2. Careful / Sensible (High Income, Low Spending)
* **Karakteristik:** Pendapatan tinggi tetapi sangat berhati-hati dalam berbelanja (rata-rata usia 40 tahun).
* **Strategi Pemasaran:**
  - Tarik minat mereka dengan kampanye promosi berbasis nilai investasi produk atau durabilitas barang.
  - Tawarkan diskon bernilai tinggi, kupon cashback besar, atau jaminan garansi produk yang lama.
  - Berikan edukasi produk (*content marketing*) yang menjelaskan alasan mengapa barang tersebut bernilai tinggi.

### 3. Impulsive / Careless (Low Income, High Spending)
* **Karakteristik:** Usia sangat muda (rata-rata 26 tahun), berpenghasilan rendah namun sangat gemar berbelanja (hedonis muda).
* **Strategi Pemasaran:**
  - Manfaatkan taktik pemasaran digital interaktif via media sosial (TikTok/Instagram) dan gandeng *influencer*.
  - Sediakan opsi pembayaran cicilan tanpa bunga (*Buy Now Pay Later / BNPL*).
  - Adakan program diskon berkala seperti *flash sale*, promo tanggal kembar, serta produk viral berharga terjangkau.

### 4. Frugal / Conservative (Low Income, Low Spending)
* **Karakteristik:** Pelanggan paruh baya (rata-rata 48 tahun), berpenghasilan rendah dan sangat hemat.
* **Strategi Pemasaran:**
  - Tawarkan produk kebutuhan dasar (*essential goods*) dengan harga ekonomis.
  - Fokuskan kampanye pada diskon langsung, beli 1 gratis 1, serta penawaran paket keluarga murah.
  - Kurangi intensitas iklan barang tersier/mewah agar tidak membuang biaya iklan.

### 5. Standard / Middle Class (Medium Income, Medium Spending)
* **Karakteristik:** Kelompok terbesar (83 orang) dengan perilaku belanja rata-rata yang stabil.
* **Strategi Pemasaran:**
  - Terapkan strategi promosi massal (*general marketing*) seperti promo musiman (Lebaran, Natal, Back-to-school).
  - Berikan promo *bundling* produk menarik untuk mendongkrak volume belanja mereka agar berpindah ke tingkat pengeluaran yang lebih tinggi.

---

## 9. 🏁 Kesimpulan

Proyek akhir ini berhasil menerapkan siklus lengkap data mining pada data transaksi mall:
1. Tahap **Data Cleaning** berhasil menangani data kotor (duplikat, data hilang, inkonsistensi teks jenis kelamin, dan pencilan), sehingga menghasilkan dataset bersih berkualitas tinggi.
2. Evaluasi menggunakan **Elbow Method** dan **Silhouette Score** membuktikan bahwa **5 Kluster** merupakan segmentasi yang paling logis dan optimal secara matematis.
3. **K-Means Clustering** memberikan hasil segmentasi yang sangat baik dengan silhouette score sebesar **0.5380**.
4. Pengelompokan ini menghasilkan pemahaman perilaku konsumen yang jelas, yang sangat berharga bagi tim manajemen mall untuk mengambil keputusan bisnis yang terukur, personal, dan efisien demi meningkatkan penjualan serta retensi pelanggan.
