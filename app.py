import streamlit as st
import math
import random
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

# =====================================================
# SESSION STATE
# =====================================================
if "locked" not in st.session_state:
    st.session_state.locked = False
if "df" not in st.session_state:
    st.session_state.df = None
if "labels" not in st.session_state:
    st.session_state.labels = None
if "clusters" not in st.session_state:
    st.session_state.clusters = None
if "data_2d" not in st.session_state:
    st.session_state.data_2d = None
if "centroids_2d" not in st.session_state:
    st.session_state.centroids_2d = None

# =====================================================
# KONFIGURASI HALAMAN
# =====================================================
st.set_page_config(
    page_title="Prototipe Segmentasi Anak Putus Sekolah",
    layout="wide"
)

st.title("📊 Prototipe Segmentasi Anak Putus Sekolah")
st.markdown(
    "Aplikasi web interaktif untuk melakukan segmentasi anak putus sekolah "
    "menggunakan algoritma **K-Means Clustering**."
)
st.divider()

# =====================================================
# SIDEBAR
# =====================================================
st.sidebar.header("⚙️ Pengaturan")
uploaded_file = st.sidebar.file_uploader("Upload Dataset CSV", type=["csv"])

K = st.sidebar.slider(
    "Jumlah Cluster (K)",
    min_value=2,
    max_value=8,
    value=4,
    disabled=st.session_state.locked
)

MAX_ITER = 100
if st.session_state.locked:
    st.sidebar.warning("🔒 Hasil klaster sudah dikunci")

# =====================================================
# FUNGSI K-MEANS (ASLI – TIDAK DIUBAH)
# =====================================================
def euclidean(a, b):
    return math.sqrt(sum((a[i] - b[i]) ** 2 for i in range(len(a))))

def init_centroids(data, k):
    return [data[i][:] for i in random.sample(range(len(data)), k)]

def assign_clusters(data, centroids):
    clusters = [[] for _ in centroids]
    labels = []
    for idx, point in enumerate(data):
        dists = [euclidean(point, c) for c in centroids]
        cidx = dists.index(min(dists))
        clusters[cidx].append((idx + 1, point))
        labels.append(cidx)
    return clusters, labels

def compute_centroids(clusters, dim):
    centroids = []
    for c in clusters:
        if not c:
            centroids.append([0] * dim)
        else:
            centroids.append(
                [sum(p[1][i] for p in c) / len(c) for i in range(dim)]
            )
    return centroids

def kategori_kerentanan(s):
    if s >= 0.60:
        return "Sangat Tinggi (Sangat Rentan)"
    elif s >= 0.40:
        return "Tinggi (Rentan)"
    elif s >= 0.30:
        return "Rendah (Sedikit Lebih Baik)"
    else:
        return "Sangat Rendah (Lebih Baik)"

def deskripsi_cluster(s):
    if s >= 0.60:
        return {
            "Karakteristik": """
• Pendidikan orang tua rendah  
• Pekerjaan tidak stabil  
• Penghasilan rendah  
• Jumlah tanggungan besar  
• Tempat tinggal tidak layak
""",
            "Tingkat": f"Skor kerentanan {s:.2f} → Sangat Tinggi (Sangat Rentan)",
            "Penyebab": """
• Tekanan ekonomi keluarga  
• Anak berpotensi bekerja  
• Rendahnya dukungan pendidikan keluarga
""",
            "Solusi": """
• Bantuan sosial prioritas (PKH, beasiswa)  
• Pendampingan keluarga intensif  
• Intervensi terpadu lintas sektor
"""
        }
    elif s >= 0.40:
        return {
            "Karakteristik": """
• Pendidikan orang tua rendah  
• Pekerjaan kurang stabil  
• Penghasilan rendah  
• Tanggungan relatif besar
""",
            "Tingkat": f"Skor kerentanan {s:.2f} → Tinggi (Rentan)",
            "Penyebab": """
• Beban ekonomi keluarga  
• Pendidikan orang tua rendah
""",
            "Solusi": """
• Bantuan finansial  
• Pelatihan keterampilan orang tua  
• Pendampingan keluarga rentan
"""
        }
    elif s >= 0.30:
        return {
            "Karakteristik": """
• Pendidikan orang tua rendah (nilai normalisasi tinggi)  
• Pekerjaan cukup stabil  
• Penghasilan cukup  
• Jumlah tanggungan sedang  
• Tempat tinggal cukup layak
""",
            "Tingkat": f"Skor kerentanan {s:.2f} → Rendah (Sedikit Lebih Baik)",
            "Penyebab": """
• Kurangnya perhatian belajar anak  
• Motivasi pendidikan keluarga belum kuat
""",
            "Solusi": """
• Program motivasi & bimbingan belajar  
• Edukasi orang tua  
• Penguatan peran wali kelas & BK
"""
        }
    else:
        return {
            "Karakteristik": """
• Kondisi ekonomi relatif baik  
• Pekerjaan orang tua stabil  
• Lingkungan tempat tinggal layak
""",
            "Tingkat": f"Skor kerentanan {s:.2f} → Sangat Rendah (Lebih Baik)",
            "Penyebab": """
• Pengawasan pendidikan belum optimal
""",
            "Solusi": """
• Monitoring berkala sekolah  
• Konseling & penguatan motivasi belajar
"""
        }

# =====================================================
# LOAD DATASET (FIX ERROR – AMAN)
# =====================================================
if uploaded_file is not None:
    try:
        df_raw = pd.read_csv(uploaded_file, header=None)
    except:
        st.error("❌ Gagal membaca file CSV.")
        st.stop()

    dataset = []
    for _, row in df_raw.iterrows():
        try:
            dataset.append([float(x) for x in row.tolist()])
        except:
            continue

    if len(dataset) == 0:
        st.error("❌ Dataset kosong atau tidak valid.")
        st.stop()

    dim = len(dataset[0])
    dataset = [row for row in dataset if len(row) == dim]
    df = pd.DataFrame(dataset)

    st.success(f"📁 Dataset dimuat: {len(dataset)} data, {dim} variabel")

    if not st.session_state.locked:
        if st.button("🚀 Proses K-Means"):
            random.seed(42)
            centroids = init_centroids(dataset, K)

            for _ in range(MAX_ITER):
                clusters, labels = assign_clusters(dataset, centroids)
                new_centroids = compute_centroids(clusters, dim)
                if new_centroids == centroids:
                    break
                centroids = new_centroids

            pca = PCA(n_components=2)
            st.session_state.data_2d = pca.fit_transform(dataset)
            st.session_state.centroids_2d = pca.transform(centroids)

            st.session_state.df = df
            st.session_state.labels = labels
            st.session_state.clusters = clusters
            st.session_state.locked = True

# =====================================================
# TAMPILKAN HASIL (SEMUA MUNCUL)
# =====================================================
if st.session_state.locked:
    df = st.session_state.df
    labels = st.session_state.labels
    data_2d = st.session_state.data_2d
    centroids_2d = st.session_state.centroids_2d

    hasil = df.copy()
    hasil["Cluster"] = [l + 1 for l in labels]

    st.subheader("🎯 Analisis Cluster")

    cluster_scores = []
    kategori_scores = []
    for i in range(1, K + 1):
        s = hasil[hasil["Cluster"] == i].drop(columns=["Cluster"]).values.mean()
        cluster_scores.append(s)
        kategori_scores.append(kategori_kerentanan(s))

    # ===== BAR CHART FINAL =====
    colors = ['#2ca02c', '#d62728', '#ff7f0e', '#17becf',
              '#9467bd', '#8c564b', '#e377c2', '#1f77b4'][:K]

    cluster_labels = [
        f"Cluster {i+1}\n{cluster_scores[i]:.2f}\n({kategori_scores[i]})"
        for i in range(K)
    ]

    fig_bar, ax_bar = plt.subplots(figsize=(9.5, 5))
    bars = ax_bar.bar(range(1, K + 1), cluster_scores,
                      color=colors, edgecolor="black")

    for bar, s in zip(bars, cluster_scores):
        ax_bar.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.015,
            f"{s:.2f}",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold"
        )

    ax_bar.set_ylabel("Skor Kerentanan")
    ax_bar.set_title("Skor Kerentanan Anak Putus Sekolah per Cluster")
    ax_bar.set_xticks(range(1, K + 1))
    ax_bar.set_xticklabels(
        cluster_labels,
        fontsize=8,
        rotation=10,
        ha="right"
    )
    ax_bar.grid(axis="y", linestyle="--", alpha=0.5)
    st.pyplot(fig_bar)

    # ===== PILIH CLUSTER =====
    cluster_idx = st.selectbox("Pilih Cluster:", range(1, K + 1))
    df_cluster = hasil[hasil["Cluster"] == cluster_idx]
    skor = df_cluster.drop(columns=["Cluster"]).values.mean()
    d = deskripsi_cluster(skor)

    st.markdown(f"""
### 📌 Ringkasan Cluster {cluster_idx}
- Jumlah Data : **{len(df_cluster)}**
- Skor Rata-rata : **{skor:.2f}**
- Tingkat Kerentanan : **{kategori_kerentanan(skor)}**
""")

    # ===== PCA SCATTER =====
    st.subheader("📈 PCA Scatter Plot")
    fig_pca, ax_pca = plt.subplots()
    for i in range(K):
        pts = data_2d[[j for j in range(len(labels)) if labels[j] == i]]
        ax_pca.scatter(
            pts[:, 0], pts[:, 1],
            alpha=0.2 if i + 1 != cluster_idx else 1,
            s=60 if i + 1 != cluster_idx else 120,
            label=f"Cluster {i+1}"
        )
    ax_pca.scatter(
        centroids_2d[:, 0], centroids_2d[:, 1],
        marker="*", s=350, c="black", label="Centroid"
    )
    ax_pca.legend()
    st.pyplot(fig_pca)

    # ===== DESKRIPSI =====
    st.markdown(f"""
<h2>🧬 Karakteristik Cluster</h2>
<div style="font-size:18px; line-height:1.7">{d['Karakteristik']}</div>

<h2>⚠️ Tingkat Kerentanan</h2>
<div style="font-size:18px; font-weight:600">{d['Tingkat']}</div>

<h2>⚠️ Penyebab Potensial Anak Putus Sekolah</h2>
<div style="font-size:18px; line-height:1.7">{d['Penyebab']}</div>

<h2>💡 Solusi dan Rekomendasi Kebijakan</h2>
<div style="font-size:18px; line-height:1.7">{d['Solusi']}</div>
""", unsafe_allow_html=True)

    st.subheader("⬇️ Unduh Anggota Cluster")
    st.download_button(
        label=f"📥 Unduh Data Cluster {cluster_idx}",
        data=df_cluster.to_csv(index=False).encode("utf-8"),
        file_name=f"anggota_cluster_{cluster_idx}.csv",
        mime="text/csv"
    )
