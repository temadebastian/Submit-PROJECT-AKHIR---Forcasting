#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PRAKTIKUM 8 - DATA MINING KOMPREHENSIF
Advanced Data Cleaning -> K-Means (Elbow) -> Apriori & FP-Growth -> Prediksi IPK & Lama Studi

Cara menjalankan (di VS Code terminal):
    pip install pandas numpy matplotlib seaborn scikit-learn mlxtend openpyxl
    python praktikum_komprehensif_NAMA.py

File data (perilaku_mahasiswa.csv / .xlsx) diletakkan di folder yang SAMA dengan skrip ini.
Di akhir proses, skrip juga membaca file kedua (forecasting_mahasiswa.csv / forcasting_mahasiswa.csv)
yang diletakkan di folder yang sama, lalu meramalkan ipk, lama_studi_semester, lulus_tepat_waktu.
Semua hasil (grafik, tabel, laporan) disimpan di folder hasil/.
"""

import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")  # backend non-interaktif: grafik langsung disimpan, tidak ditampilkan
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from mlxtend.frequent_patterns import apriori, fpgrowth, association_rules

warnings.filterwarnings("ignore")
try:  # supaya karakter Indonesia/simbol tidak error di terminal Windows
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

# ----------------------------------------------------------------------------
# PENGATURAN UMUM
# ----------------------------------------------------------------------------
SEED = 42                      # seed tetap agar hasil bisa direproduksi
np.random.seed(SEED)
BASE = os.path.dirname(os.path.abspath(__file__))
HASIL = os.path.join(BASE, "hasil")
os.makedirs(HASIL, exist_ok=True)
sns.set_theme(style="whitegrid")

RINGKAS = {}                   # wadah ringkasan hasil, dipakai untuk laporan_kesimpulan.txt

# Kolom numerik pada data
KOLOM_NUMERIK = [
    "semester", "umur", "jam_belajar_per_hari", "jam_sosmed_per_hari", "jam_tidur_mlm",
    "jam_olahraga_minggu", "pct_kehadiran", "jml_tugas_smt", "jml_praktikum_smt",
    "kegiatan_organisasi", "akses_lms_minggu", "stress_level", "ipk_smt_lalu",
    "ipk", "lama_studi_tahun",
]
KOLOM_KATEGORI = ["gender", "prodi", "status"]
# Kolom bilangan bulat (dibulatkan setelah imputasi)
KOLOM_BULAT = ["semester", "umur", "jml_tugas_smt", "jml_praktikum_smt",
               "kegiatan_organisasi", "akses_lms_minggu", "stress_level"]

# Batas nilai yang MASUK AKAL (di luar batas = absurd -> dijadikan NaN)
BATAS_VALID = {
    "semester": (1, 14), "umur": (15, 40),
    "jam_belajar_per_hari": (0, 16), "jam_sosmed_per_hari": (0, 16),
    "jam_tidur_mlm": (2, 12), "jam_olahraga_minggu": (0, 30),
    "pct_kehadiran": (0, 100), "jml_tugas_smt": (0, 50), "jml_praktikum_smt": (0, 30),
    "kegiatan_organisasi": (0, 10), "akses_lms_minggu": (0, 100),
    "stress_level": (1, 10), "ipk_smt_lalu": (0, 4), "ipk": (0, 4),
    "lama_studi_tahun": (0.5, 10),
}

# Fitur perilaku (tanpa ipk, lama_studi_tahun, status)
FITUR_PERILAKU = [
    "jam_belajar_per_hari", "jam_sosmed_per_hari", "jam_tidur_mlm", "jam_olahraga_minggu",
    "pct_kehadiran", "jml_tugas_smt", "jml_praktikum_smt", "kegiatan_organisasi",
    "akses_lms_minggu", "stress_level",
]
# Fitur untuk prediksi = perilaku + IPK semester lalu (riwayat akademik)
FITUR_PREDIKSI = FITUR_PERILAKU + ["ipk_smt_lalu"]

# --- Pengaturan forecasting (file kedua) ---
# Nama file yang dicari (ejaan 'forcasting' pada soal juga didukung)
NAMA_FILE_FORECAST = ["forecasting_mahasiswa.csv", "forcasting_mahasiswa.csv",
                      "forecasting_mahasiswa.xlsx", "forcasting_mahasiswa.xlsx",
                      "forcasting_mahasiswa_1.csv", "forecasting_mahasiswa_1.csv"]
# Fitur yang ADA di kedua file (data latih praktikum 8 dan file forecasting)
FITUR_FORECAST = ["jam_belajar_per_hari", "jam_sosmed_per_hari", "jam_tidur_mlm", "pct_kehadiran"]
# Pemetaan kolom file forecasting -> fitur model: (nama kolom, pembagi satuan)
ALIAS_FORECAST = {
    "jam_belajar_per_hari": [("jam_belajar_per_hari", 1), ("studi_jam_per_minggu", 7),
                             ("jam_belajar_per_minggu", 7)],
    "jam_sosmed_per_hari": [("jam_sosmed_per_hari", 1)],
    "jam_tidur_mlm": [("jam_tidur_per_malam", 1), ("jam_tidur_mlm", 1)],
    "pct_kehadiran": [("tingkat_kehadiran_persen", 1), ("pct_kehadiran", 1)],
}

PLACEHOLDER = ["?", "", " ", "NA", "N/A", "na", "n/a", "-", "--", "null", "NULL", "None"]


def simpan(fig, nama):
    """Simpan figure ke folder hasil/ lalu tutup figure agar memori tidak penuh."""
    fig.tight_layout()
    fig.savefig(os.path.join(HASIL, nama), dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"   [simpan] hasil/{nama}")


def simpan_csv(df, nama, index=False):
    """Simpan DataFrame ke folder hasil/ (utf-8-sig supaya rapi saat dibuka di Excel)."""
    df.to_csv(os.path.join(HASIL, nama), index=index, encoding="utf-8-sig")
    print(f"   [simpan] hasil/{nama}")


def judul(teks):
    print("\n" + "=" * 78)
    print(teks)
    print("=" * 78)


def _cari_dan_baca(kandidat):
    """Cari file (CSV/Excel) di folder skrip atau folder kerja; kembalikan DataFrame atau None."""
    for nama in kandidat:
        for folder in (BASE, os.getcwd()):
            path = os.path.join(folder, nama)
            if os.path.exists(path):
                print(f"Membaca data: {path}")
                if nama.lower().endswith(".csv"):
                    return pd.read_csv(path)
                return pd.read_excel(path)
    return None


def baca_data():
    """Baca data utama dari CSV atau Excel yang berada di folder yang sama dengan skrip."""
    df = _cari_dan_baca(["perilaku_mahasiswa.csv", "data_perilaku_mahasiswa.csv",
                         "perilaku_mahasiswa.xlsx", "perilaku_mahasiswa.xls"])
    if df is None:
        raise FileNotFoundError(
            "File perilaku_mahasiswa.csv/.xlsx tidak ditemukan. "
            "Letakkan di folder yang sama dengan skrip ini."
        )
    return df


# ============================================================================
# TAHAP 1: ADVANCED DATA CLEANING
# ============================================================================
def cleaning(df):
    judul("TAHAP 1 - ADVANCED DATA CLEANING")

    # ---- 4.1 Eksplorasi awal -------------------------------------------------
    # Tujuan: mengenali kondisi data mentah sebelum disentuh.
    print("\n[4.1] Eksplorasi awal")
    print("Shape   :", df.shape)
    print("Kolom   :", list(df.columns))
    print("Tipe data:\n", df.dtypes.to_string())
    print("Contoh 10 baris:\n", df.head(10).to_string())

    kolom_hist = ["jam_belajar_per_hari", "jam_sosmed_per_hari", "jam_tidur_mlm",
                  "pct_kehadiran", "ipk", "lama_studi_tahun"]
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    for ax, c in zip(axes.ravel(), kolom_hist):
        pd.to_numeric(df[c], errors="coerce").hist(ax=ax, bins=40, color="#4C72B0")
        ax.set_title(f"{c} (data mentah)")
    fig.suptitle("T01 - Eksplorasi awal: histogram data masih kotor", fontsize=13)
    simpan(fig, "T01_eksplorasi.png")

    # ---- 4.2 Analisis missing ------------------------------------------------
    # Placeholder seperti "?" dihitung sebagai missing juga agar gambaran akurat.
    print("\n[4.2] Analisis missing value")
    df = df.copy()
    efektif = df.replace(PLACEHOLDER, np.nan)
    n_miss = efektif.isna().sum()
    pct_miss = (n_miss / len(df) * 100).round(2)
    tabel_miss = pd.DataFrame({"jumlah_missing": n_miss, "persen_missing": pct_miss})
    print(tabel_miss.to_string())

    fig, ax = plt.subplots(figsize=(11, 5))
    pct_miss.sort_values(ascending=False).plot(kind="bar", ax=ax, color="#C44E52")
    ax.axhline(90, color="k", ls="--", lw=1, label="batas drop 90%")
    ax.set_ylabel("% missing")
    ax.set_title("T02 - Persentase missing per kolom")
    ax.legend()
    simpan(fig, "T02_missing.png")

    # Kolom yang >90% kosong tidak informatif -> dibuang
    kolom_drop = pct_miss[pct_miss > 90].index.tolist()
    df = df.drop(columns=kolom_drop)
    print(f"Kolom >90% kosong yang di-DROP: {kolom_drop}")

    # ---- 4.3 Duplikat --------------------------------------------------------
    # (a) baris yang identik 100%; (b) id_mahasiswa kembar (mahasiswa yang sama
    # tercatat dua kali, kadang dengan isian missing berbeda) -> simpan baris terlengkap.
    print("\n[4.3] Duplikat")
    n0 = len(df)
    print(f"Sebelum: {n0} baris | duplikat persis: {df.duplicated().sum()} "
          f"| id kembar: {df['id_mahasiswa'].duplicated().sum()}")
    df = df.drop_duplicates()
    df["_n_kosong"] = df.replace(PLACEHOLDER, np.nan).isna().sum(axis=1)
    df = (df.sort_values("_n_kosong", kind="stable")
            .drop_duplicates(subset="id_mahasiswa", keep="first")
            .drop(columns="_n_kosong")
            .sort_values("id_mahasiswa")
            .reset_index(drop=True))
    print(f"Sesudah: {len(df)} baris (dihapus {n0 - len(df)})")

    # ---- 4.4 Standardisasi label kategorikal --------------------------------
    # Variasi penulisan harus disatukan agar satu kategori tidak terpecah.
    print("\n[4.4] Standardisasi label kategorikal")
    peta_gender = {"laki-laki": "Laki-laki", "laki laki": "Laki-laki", "laki": "Laki-laki",
                   "pria": "Laki-laki", "l": "Laki-laki",
                   "perempuan": "Perempuan", "wanita": "Perempuan", "p": "Perempuan"}
    df["gender"] = (df["gender"].astype(str).str.strip().str.lower()
                    .map(peta_gender))

    peta_prodi = {"teknik info": "Teknik Informatika", "teknik informatika": "Teknik Informatika",
                  "ti": "Teknik Informatika",
                  "si": "Sistem Informasi", "sistem informasi": "Sistem Informasi",
                  "manajemen": "Manajemen", "akuntansi": "Akuntansi",
                  "teknik sipil": "Teknik Sipil", "teknik elektro": "Teknik Elektro"}
    kunci = (df["prodi"].astype(str).str.strip().str.lower()
             .str.replace(r"\s+", " ", regex=True))
    df["prodi"] = kunci.map(peta_prodi).fillna(kunci.str.title())

    df["status"] = df["status"].astype(str).str.strip().str.title()
    df["status"] = df["status"].replace({"Tepat waktu": "Tepat Waktu", "Nan": np.nan})
    print("Gender:", df["gender"].value_counts(dropna=False).to_dict())
    print("Prodi :", df["prodi"].value_counts(dropna=False).to_dict())
    print("Status:", df["status"].value_counts(dropna=False).to_dict())

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.countplot(data=df, y="prodi", order=df["prodi"].value_counts().index,
                  ax=ax, color="#55A868")
    ax.set_title("T03 - Distribusi program studi (setelah standardisasi)")
    simpan(fig, "T03_prodi.png")

    # ---- 4.5 Koreksi tipe data ----------------------------------------------
    # Kolom yang terbaca string (ada "?", "+9", dll.) dipaksa menjadi numerik.
    print("\n[4.5] Koreksi tipe data")
    for c in KOLOM_NUMERIK:
        sebelum = df[c].isna().sum()
        df[c] = pd.to_numeric(df[c], errors="coerce")
        tambahan = df[c].isna().sum() - sebelum
        if tambahan > 0:
            print(f"   {c}: {tambahan} nilai non-numerik diubah menjadi NaN")
    print(df[KOLOM_NUMERIK].dtypes.to_string())

    # ---- 4.6 Outlier ---------------------------------------------------------
    print("\n[4.6] Outlier (IQR + nilai absurd)")
    # Boxplot SEBELUM penanganan, satu panel per kolom (skala masing-masing).
    fig, axes = plt.subplots(4, 4, figsize=(16, 13))
    for ax, c in zip(axes.ravel(), KOLOM_NUMERIK):
        sns.boxplot(x=df[c], ax=ax, color="#8172B2", fliersize=2)
        ax.set_title(c, fontsize=9)
        ax.set_xlabel("")
    for ax in axes.ravel()[len(KOLOM_NUMERIK):]:
        ax.axis("off")
    fig.suptitle("T04 - Boxplot sebelum penanganan outlier", fontsize=13)
    simpan(fig, "T04_boxplot.png")

    baris = []
    for c in KOLOM_NUMERIK:
        q1, q3 = df[c].quantile(0.25), df[c].quantile(0.75)
        iqr = q3 - q1
        bawah, atas = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n_iqr = int(((df[c] < bawah) | (df[c] > atas)).sum())
        lo, hi = BATAS_VALID[c]
        absurd = (df[c] < lo) | (df[c] > hi)
        baris.append({"kolom": c, "Q1": q1, "Q3": q3, "batas_bawah_IQR": round(bawah, 2),
                      "batas_atas_IQR": round(atas, 2), "n_di_luar_IQR": n_iqr,
                      "batas_valid": f"{lo} s.d. {hi}", "n_absurd": int(absurd.sum())})
        # Koreksi: nilai absurd -> NaN (baris tidak dibuang)
        df.loc[absurd, c] = np.nan
    tabel_outlier = pd.DataFrame(baris)
    print(tabel_outlier.to_string(index=False))
    simpan_csv(tabel_outlier, "T04_ringkasan_outlier.csv")
    print("Catatan: IQR hanya sebagai indikator; yang diubah menjadi NaN hanya nilai ABSURD "
          "(mustahil secara logika), karena nilai ekstrem yang wajar tetap data asli.")

    # ---- 4.7 Imputasi --------------------------------------------------------
    # Median untuk numerik (kebal outlier), modus untuk kategorikal.
    print("\n[4.7] Imputasi")
    print("Total missing sebelum imputasi:", int(df.drop(columns="id_mahasiswa").isna().sum().sum()))
    for c in KOLOM_NUMERIK:
        df[c] = df[c].fillna(df[c].median())
    for c in KOLOM_KATEGORI:
        df[c] = df[c].fillna(df[c].mode().iloc[0])
    for c in KOLOM_BULAT:
        df[c] = df[c].round().astype(int)
    print("Missing tersisa:", int(df.isna().sum().sum()))

    # ---- 4.8 Validasi & korelasi --------------------------------------------
    print("\n[4.8] Validasi akhir")
    print("Shape            :", df.shape)
    print("Total missing    :", int(df.isna().sum().sum()))
    print("Duplikat (baris) :", int(df.duplicated().sum()))
    print("Duplikat (id)    :", int(df["id_mahasiswa"].duplicated().sum()))
    print(df[KOLOM_NUMERIK].describe().T.round(2).to_string())

    fig, ax = plt.subplots(figsize=(13, 10))
    sns.heatmap(df[KOLOM_NUMERIK].corr(), annot=True, fmt=".2f", cmap="coolwarm",
                center=0, annot_kws={"size": 7}, ax=ax)
    ax.set_title("T05 - Korelasi variabel numerik (data bersih)")
    simpan(fig, "T05_korelasi.png")
    simpan_csv(df, "T06_data_bersih.csv")

    RINGKAS["n_baris"], RINGKAS["n_kolom"] = df.shape
    return df


# ============================================================================
# TAHAP 2: K-MEANS + ELBOW
# ============================================================================
def _titik_siku(k_list, wcss):
    """Titik siku = titik pada kurva WCSS yang paling jauh dari garis lurus
    penghubung titik pertama dan terakhir (metode jarak maksimum / 'kneedle')."""
    x = np.array(k_list, dtype=float)
    y = np.array(wcss, dtype=float)
    xn = (x - x.min()) / (x.max() - x.min())
    yn = (y - y.min()) / (y.max() - y.min())
    # jarak tegak lurus ke garis dari (0,1) ke (1,0): x + y - 1 = 0
    jarak = np.abs(xn + yn - 1) / np.sqrt(2)
    return int(x[np.argmax(jarak)])


def clustering(df):
    judul("TAHAP 2 - K-MEANS CLUSTERING (METODE ELBOW)")

    # 1-2. Fitur perilaku + standardisasi (agar skala tiap fitur tidak membiaskan jarak)
    X = df[FITUR_PERILAKU].copy()
    Xs = StandardScaler().fit_transform(X)
    print("Fitur klaster:", FITUR_PERILAKU)

    # 3. k = 2..10: catat WCSS (inertia) dan silhouette
    k_list = list(range(2, 11))
    wcss, sil = [], []
    for k in k_list:
        km = KMeans(n_clusters=k, n_init=10, random_state=SEED)
        lab = km.fit_predict(Xs)
        wcss.append(km.inertia_)
        # silhouette dihitung pada sampel 10.000 baris agar cepat (O(n^2))
        sil.append(silhouette_score(Xs, lab, sample_size=10000, random_state=SEED))
        print(f"   k={k:2d} | WCSS={km.inertia_:12.1f} | silhouette={sil[-1]:.4f}")

    # 4. Plot dua panel
    k_siku = _titik_siku(k_list, wcss)
    k_sil = k_list[int(np.argmax(sil))]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].plot(k_list, wcss, "o-", color="#4C72B0")
    axes[0].axvline(k_siku, color="red", ls="--", label=f"siku k={k_siku}")
    axes[0].set(title="Metode Elbow (WCSS)", xlabel="jumlah klaster k", ylabel="WCSS")
    axes[0].legend()
    axes[1].plot(k_list, sil, "s-", color="#55A868")
    axes[1].axvline(k_sil, color="red", ls="--", label=f"silhouette terbaik k={k_sil}")
    axes[1].set(title="Silhouette Score", xlabel="jumlah klaster k", ylabel="silhouette")
    axes[1].legend()
    fig.suptitle("T07 - Penentuan jumlah klaster", fontsize=13)
    simpan(fig, "T07_elbow.png")
    simpan_csv(pd.DataFrame({"k": k_list, "WCSS": wcss, "silhouette": sil}), "T07_elbow_tabel.csv")

    # 5. Tentukan k optimal: gabungan siku elbow dan silhouette.
    #    Aturan: pakai k siku; bila silhouette di k siku jauh di bawah silhouette terbaik
    #    (< 90% nilainya), pakai k dari silhouette terbaik.
    sil_siku = sil[k_list.index(k_siku)]
    if sil_siku >= 0.90 * max(sil):
        k_opt = k_siku
        alasan = (f"titik siku elbow di k={k_siku} dan silhouette-nya ({sil_siku:.3f}) "
                  f"sudah mendekati yang terbaik ({max(sil):.3f})")
    else:
        k_opt = k_sil
        alasan = (f"silhouette di k siku ({k_siku}) hanya {sil_siku:.3f}, jauh di bawah "
                  f"silhouette terbaik {max(sil):.3f} pada k={k_sil}")
    print(f"\nk siku (elbow) = {k_siku} | k silhouette terbaik = {k_sil} -> k terpilih = {k_opt}")
    print("Alasan:", alasan)

    # 6. Fit ulang dengan k optimal
    km = KMeans(n_clusters=k_opt, n_init=10, random_state=SEED)
    lab = km.fit_predict(Xs)
    # Urutkan nomor klaster berdasarkan rata-rata IPK (klaster 0 = IPK terendah)
    urut = pd.Series(df["ipk"].values).groupby(lab).mean().sort_values().index.tolist()
    peta = {lama: baru for baru, lama in enumerate(urut)}
    df = df.copy()
    df["klaster"] = pd.Series(lab).map(peta).values

    # 7. Visualisasi PCA 2D
    pca = PCA(n_components=2, random_state=SEED)
    P = pca.fit_transform(Xs)
    idx = np.random.RandomState(SEED).choice(len(df), size=min(8000, len(df)), replace=False)
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.scatterplot(x=P[idx, 0], y=P[idx, 1], hue=df["klaster"].values[idx],
                    palette="tab10", s=12, alpha=0.6, ax=ax)
    ax.set(title=f"T08 - Sebaran klaster (PCA 2D, k={k_opt}, sampel {len(idx)} titik)",
           xlabel=f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)",
           ylabel=f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
    ax.legend(title="klaster")
    simpan(fig, "T08_klaster.png")

    # 8. Profil klaster
    kolom_profil = FITUR_PERILAKU + ["ipk_smt_lalu", "ipk", "lama_studi_tahun"]
    profil = df.groupby("klaster")[kolom_profil].mean().round(2)
    profil.insert(0, "jumlah_mahasiswa", df["klaster"].value_counts().sort_index())
    print("\nProfil klaster (rata-rata):\n", profil.T.to_string())
    simpan_csv(profil, "T09_profil_klaster.csv", index=True)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.boxplot(data=df, x="klaster", y="ipk", ax=axes[0], palette="tab10")
    axes[0].set_title("IPK per klaster")
    sns.boxplot(data=df, x="klaster", y="lama_studi_tahun", ax=axes[1], palette="tab10")
    axes[1].set_title("Lama studi (tahun) per klaster")
    fig.suptitle("T10 - IPK dan lama studi per klaster", fontsize=13)
    simpan(fig, "T10_klaster_ipk.png")

    RINGKAS.update(k_opt=k_opt, k_siku=k_siku, k_sil=k_sil, alasan_k=alasan,
                   silhouette_k=float(sil[k_list.index(k_opt)]), profil=profil)
    return df


# ============================================================================
# TAHAP 3: APRIORI & FP-GROWTH
# ============================================================================
def _diskritisasi(seri, prefix):
    """Ubah numerik -> Rendah/Sedang/Tinggi memakai persentil 33% & 66%,
    lalu beri prefix (mis. 'belajar=Tinggi') agar aturan mudah dibaca."""
    q1, q2 = seri.quantile([1 / 3, 2 / 3])
    kat = pd.cut(seri, bins=[-np.inf, q1, q2, np.inf],
                 labels=["Rendah", "Sedang", "Tinggi"], duplicates="drop") \
        if q1 < q2 else pd.cut(seri, bins=[-np.inf, q1, np.inf], labels=["Rendah", "Tinggi"])
    return prefix + "=" + kat.astype(str)


def _buat_aturan(itemsets, n_transaksi, min_conf=0.55):
    """Bangun association rules (lift >= 1.0) lalu filter confidence >= min_conf.
    Dibuat kompatibel dengan berbagai versi mlxtend."""
    if itemsets.empty:
        return pd.DataFrame()
    try:  # mlxtend >= 0.24 memerlukan num_itemsets
        r = association_rules(itemsets, num_itemsets=n_transaksi, metric="lift", min_threshold=1.0)
    except TypeError:  # mlxtend lebih lama
        r = association_rules(itemsets, metric="lift", min_threshold=1.0)
    r = r[r["confidence"] >= min_conf].copy()
    return r.sort_values("lift", ascending=False).reset_index(drop=True)


def _rapikan(r):
    """Ubah frozenset menjadi teks dan ambil kolom penting."""
    out = r.copy()
    out["antecedents"] = out["antecedents"].apply(lambda s: " & ".join(sorted(s)))
    out["consequents"] = out["consequents"].apply(lambda s: " & ".join(sorted(s)))
    return out[["antecedents", "consequents", "support", "confidence", "lift"]].round(4)


def asosiasi(df):
    judul("TAHAP 3 - ASOSIASI: APRIORI vs FP-GROWTH")
    MIN_SUP, MIN_CONF = 0.10, 0.55

    # 1. Diskritisasi fitur numerik menjadi kategori (dengan prefix)
    kat = pd.DataFrame({
        "belajar": _diskritisasi(df["jam_belajar_per_hari"], "belajar"),
        "sosmed": _diskritisasi(df["jam_sosmed_per_hari"], "sosmed"),
        "tidur": _diskritisasi(df["jam_tidur_mlm"], "tidur"),
        "olahraga": _diskritisasi(df["jam_olahraga_minggu"], "olahraga"),
        "hadir": _diskritisasi(df["pct_kehadiran"], "hadir"),
        "lms": _diskritisasi(df["akses_lms_minggu"], "lms"),
        "stress": _diskritisasi(df["stress_level"], "stress"),
        "organisasi": _diskritisasi(df["kegiatan_organisasi"], "organisasi"),
        "ipklalu": _diskritisasi(df["ipk_smt_lalu"], "ipklalu"),
        "ipk": _diskritisasi(df["ipk"], "ipk"),
        "studi": _diskritisasi(df["lama_studi_tahun"], "studi"),
        "status": "status=" + df["status"].str.replace(" ", ""),
    })
    print("Contoh transaksi terdiskritisasi:\n", kat.head(5).to_string())

    # 2. One-hot Boolean (nilai sudah berprefix, jadi prefix kosong)
    trx = pd.get_dummies(kat, prefix="", prefix_sep="", dtype=bool)
    trx = trx.loc[:, trx.sum() > 0]
    trx = trx.T.groupby(level=0).max().T  # jaga-jaga bila ada nama kolom kembar
    print(f"Matriks transaksi: {trx.shape[0]} transaksi x {trx.shape[1]} item")

    # 3. Apriori
    t0 = time.perf_counter()
    iset_ap = apriori(trx, min_support=MIN_SUP, use_colnames=True)
    waktu_ap = time.perf_counter() - t0
    rules_ap = _buat_aturan(iset_ap, len(trx), MIN_CONF)

    # 4. FP-Growth pada ambang yang sama
    t0 = time.perf_counter()
    iset_fp = fpgrowth(trx, min_support=MIN_SUP, use_colnames=True)
    waktu_fp = time.perf_counter() - t0
    rules_fp = _buat_aturan(iset_fp, len(trx), MIN_CONF)

    # 5. Bandingkan
    s_ap = {frozenset(x) for x in iset_ap["itemsets"]}
    s_fp = {frozenset(x) for x in iset_fp["itemsets"]}
    r_ap = {(a, c) for a, c in zip(rules_ap["antecedents"], rules_ap["consequents"])}
    r_fp = {(a, c) for a, c in zip(rules_fp["antecedents"], rules_fp["consequents"])}
    sama_itemset, sama_rule = (s_ap == s_fp), (r_ap == r_fp)
    print(f"\n{'Metode':<10}{'Itemset':>10}{'Aturan':>10}{'Waktu (dtk)':>14}")
    print(f"{'Apriori':<10}{len(iset_ap):>10}{len(rules_ap):>10}{waktu_ap:>14.3f}")
    print(f"{'FP-Growth':<10}{len(iset_fp):>10}{len(rules_fp):>10}{waktu_fp:>14.3f}")
    print("Itemset sama persis?", sama_itemset, "| Aturan sama persis?", sama_rule)
    kesimpulan_banding = (
        "Hasil Apriori dan FP-Growth SAMA (itemset dan aturan identik); FP-Growth hanya "
        f"berbeda pada kecepatan ({waktu_fp:.2f} dtk vs {waktu_ap:.2f} dtk)."
        if sama_itemset and sama_rule else
        "Hasil Apriori dan FP-Growth BERBEDA, periksa kembali ambang dan data.")
    print(kesimpulan_banding)

    # 6. Simpan 30 aturan terbaik (urut lift)
    top_ap, top_fp = _rapikan(rules_ap).head(30), _rapikan(rules_fp).head(30)
    simpan_csv(top_ap, "T11_rules_apriori.csv")
    simpan_csv(top_fp, "T11_rules_fpgrowth.csv")
    print("\n10 aturan teratas (Apriori):\n", top_ap.head(10).to_string(index=False))

    # 7. Grafik: top-15 aturan berdasarkan lift
    top15 = top_ap.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(12, 7))
    label = top15["antecedents"] + "  =>  " + top15["consequents"]
    ax.barh(label, top15["lift"], color="#4C72B0")
    ax.set(xlabel="lift", title="T12 - 15 aturan asosiasi teratas (berdasarkan lift)")
    ax.tick_params(axis="y", labelsize=7)
    simpan(fig, "T12_top_rules.png")

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharex=True, sharey=True)
    vmax = max(rules_ap["lift"].max() if len(rules_ap) else 1,
               rules_fp["lift"].max() if len(rules_fp) else 1)
    for ax, r, nama in zip(axes, (rules_ap, rules_fp), ("Apriori", "FP-Growth")):
        sc = ax.scatter(r["support"], r["confidence"], c=r["lift"], cmap="viridis",
                        s=18, alpha=0.7, vmin=1, vmax=vmax)
        ax.set(title=f"{nama} ({len(r)} aturan)", xlabel="support", ylabel="confidence")
    fig.colorbar(sc, ax=axes, label="lift")
    fig.suptitle("T13 - Support vs Confidence (warna = lift)", fontsize=13)
    fig.savefig(os.path.join(HASIL, "T13_support_conf.png"), dpi=120, bbox_inches="tight")
    plt.close(fig)
    print("   [simpan] hasil/T13_support_conf.png")

    # 3 aturan terkuat (unik per pasangan itemset, supaya A=>B dan B=>A tidak dihitung dua kali)
    tiga, terlihat = [], set()
    for _, row in _rapikan(rules_ap).iterrows():
        kunci = frozenset((row["antecedents"] + " & " + row["consequents"]).split(" & "))
        if kunci not in terlihat:
            terlihat.add(kunci)
            tiga.append(row)
        if len(tiga) == 3:
            break

    RINGKAS.update(n_iset_ap=len(iset_ap), n_iset_fp=len(iset_fp),
                   n_rule_ap=len(rules_ap), n_rule_fp=len(rules_fp),
                   sama_itemset=sama_itemset, sama_rule=sama_rule,
                   banding=kesimpulan_banding, tiga_aturan=tiga,
                   waktu_ap=waktu_ap, waktu_fp=waktu_fp)


# ============================================================================
# TAHAP 4: PREDIKSI
# ============================================================================
def prediksi(df):
    judul("TAHAP 4 - PREDIKSI IPK & LAMA STUDI (RANDOM FOREST)")

    X = df[FITUR_PREDIKSI]                     # 1. fitur perilaku bersih
    targets = {"ipk": df["ipk"], "lama_studi_tahun": df["lama_studi_tahun"]}  # 2. dua target

    model, hasil, pred_uji, importance = {}, [], {}, {}
    for nama, y in targets.items():
        # 3. split 70/30 dengan random_state tetap
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.30, random_state=SEED)
        # 4. Random Forest
        rf = RandomForestRegressor(n_estimators=150, min_samples_leaf=3, n_jobs=-1,
                                   random_state=SEED)
        rf.fit(Xtr, ytr)
        yp = rf.predict(Xte)
        # 5. metrik pada data uji
        mae = mean_absolute_error(yte, yp)
        rmse = float(np.sqrt(mean_squared_error(yte, yp)))
        r2 = r2_score(yte, yp)
        hasil.append({"target": nama, "MAE": round(mae, 4), "RMSE": round(rmse, 4), "R2": round(r2, 4)})
        model[nama], pred_uji[nama] = rf, (yte, yp)
        importance[nama] = pd.Series(rf.feature_importances_, index=FITUR_PREDIKSI)
        print(f"   {nama:<18} MAE={mae:.4f}  RMSE={rmse:.4f}  R2={r2:.4f}")
    tabel_metrik = pd.DataFrame(hasil)
    simpan_csv(tabel_metrik, "T14_metrik_model.csv")

    # 6. Scatter aktual vs prediksi
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    for ax, (nama, (yte, yp)) in zip(axes, pred_uji.items()):
        ax.scatter(yte, yp, s=6, alpha=0.3, color="#4C72B0")
        lim = [min(yte.min(), yp.min()), max(yte.max(), yp.max())]
        ax.plot(lim, lim, "r--", lw=1.2, label="prediksi sempurna")
        r2 = tabel_metrik.set_index("target").loc[nama, "R2"]
        ax.set(title=f"{nama} (R2={r2:.3f})", xlabel="aktual", ylabel="prediksi")
        ax.legend()
    fig.suptitle("T14 - Nilai aktual vs prediksi (data uji)", fontsize=13)
    simpan(fig, "T14_prediksi.png")

    # 7. Feature importance
    imp = pd.DataFrame(importance).round(4).sort_values("ipk", ascending=False)
    imp.index.name = "fitur"
    simpan_csv(imp, "T16_importance.csv", index=True)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for ax, nama in zip(axes, importance):
        importance[nama].sort_values().plot(kind="barh", ax=ax, color="#55A868")
        ax.set_title(f"Target: {nama}")
        ax.set_xlabel("feature importance")
    fig.suptitle("T15 - Feature importance Random Forest", fontsize=13)
    simpan(fig, "T15_feature_importance.png")
    print("\nFeature importance:\n", imp.to_string())

    # ---- Pola arah hubungan (korelasi Spearman) untuk interpretasi laporan
    korelasi = pd.DataFrame({
        "ipk": df[FITUR_PREDIKSI].corrwith(df["ipk"], method="spearman"),
        "lama_studi_tahun": df[FITUR_PREDIKSI].corrwith(df["lama_studi_tahun"], method="spearman"),
    }).round(3)
    print("\nKorelasi Spearman fitur vs target:\n", korelasi.to_string())

    RINGKAS.update(metrik=tabel_metrik, importance=importance, korelasi=korelasi)

    skenario(df, model)   # bonus
    return model


# ============================================================================
# BONUS: PREDIKSI SKENARIO PERILAKU
# ============================================================================
def skenario(df, model):
    judul("BONUS - PREDIKSI SKENARIO PERILAKU")
    dasar = df[FITUR_PREDIKSI].median()        # fitur yang tidak disebut = median
    profil = {
        "Disiplin": {"jam_belajar_per_hari": 8, "jam_sosmed_per_hari": 1, "jam_tidur_mlm": 7,
                     "pct_kehadiran": 98, "stress_level": 4},
        "Candu sosmed": {"jam_belajar_per_hari": 2, "jam_sosmed_per_hari": 9, "jam_tidur_mlm": 5,
                         "pct_kehadiran": 62, "stress_level": 8},
        "Umum/rata-rata": {},
    }
    baris = []
    for nama, ubah in profil.items():
        x = dasar.copy()
        for k, v in ubah.items():
            x[k] = v
        x = pd.DataFrame([x], columns=FITUR_PREDIKSI)
        p_ipk = float(model["ipk"].predict(x)[0])
        p_studi = float(model["lama_studi_tahun"].predict(x)[0])
        baris.append({"profil": nama, "prediksi_ipk": round(p_ipk, 2),
                      "prediksi_lama_studi_tahun": round(p_studi, 2)})
        print(f"   {nama:<16} -> IPK {p_ipk:.2f} | lama studi {p_studi:.2f} tahun")
    tabel = pd.DataFrame(baris)
    simpan_csv(tabel, "T17_prediksi_skenario.csv")
    RINGKAS["skenario"] = tabel


# ============================================================================
# TAHAP 5: FORECASTING UNTUK FILE KEDUA (forecasting_mahasiswa.csv)
# ============================================================================
def forecasting(df_latih):
    """Latih model dari data bersih praktikum 8, lalu ramalkan ipk, lama studi (semester)
    dan lulus tepat waktu untuk mahasiswa pada file forecasting."""
    judul("TAHAP 5 - FORECASTING: ipk, lama_studi_semester, lulus_tepat_waktu")

    df_f = _cari_dan_baca(NAMA_FILE_FORECAST)
    if df_f is None:
        print("PERINGATAN: file forecasting_mahasiswa.csv tidak ditemukan di folder skrip. "
              "Tahap forecasting dilewati.")
        return
    print("Shape file forecasting:", df_f.shape)
    print("Kolom:", list(df_f.columns))

    # ---- (a) Rapikan file forecasting (baris duplikat, placeholder, tipe data) ----
    df_f = df_f.replace(PLACEHOLDER, np.nan)
    n0 = len(df_f)
    df_f = df_f.drop_duplicates()
    if "nim" in df_f.columns:
        df_f = df_f.drop_duplicates(subset="nim", keep="first")
    df_f = df_f.reset_index(drop=True)
    print(f"Baris: {n0} -> {len(df_f)} setelah hapus duplikat")

    # ---- (b) Samakan kolom dengan fitur model (konversi satuan bila perlu) ----
    # File forecasting memuat kolom yang berbeda dari data latih. Hanya fitur yang
    # setara di kedua file yang dipakai, supaya model tidak menebak dari fitur fiktif.
    kol = {c.strip().lower(): c for c in df_f.columns}
    X = pd.DataFrame(index=df_f.index)
    catatan = []
    for fitur, opsi in ALIAS_FORECAST.items():
        pilih = next(((kol[n], b) for n, b in opsi if n in kol), None)
        if pilih:
            X[fitur] = pd.to_numeric(df_f[pilih[0]], errors="coerce") / pilih[1]
            ket = f"{fitur} <- {pilih[0]}" + (f" / {pilih[1]} (jam per minggu -> per hari)" if pilih[1] != 1 else "")
        else:
            X[fitur] = np.nan
            ket = f"{fitur}: kolom tidak ada di file -> diisi median data latih"
        catatan.append(ket)
        print("   pemetaan:", ket)

    # nilai absurd -> NaN -> diisi median data latih (aturan sama seperti Tahap 1)
    median_latih = df_latih[FITUR_FORECAST].median()
    for f in FITUR_FORECAST:
        lo, hi = BATAS_VALID[f]
        X.loc[(X[f] < lo) | (X[f] > hi), f] = np.nan
    n_imputasi = int(X.isna().sum().sum())
    X = X.fillna(median_latih)
    print(f"Nilai kosong/absurd yang diisi median data latih: {n_imputasi}")

    # nilai di luar rentang data latih (Random Forest tidak bisa mengekstrapolasi)
    luar = {}
    for f in FITUR_FORECAST:
        n = int(((X[f] < df_latih[f].min()) | (X[f] > df_latih[f].max())).sum())
        if n:
            luar[f] = n
    if luar:
        print("Catatan: nilai di luar rentang data latih (prediksi ditahan di batas pola yang dipelajari):", luar)

    # ---- (c) Latih model dari data praktikum 8 + evaluasi hold-out 70/30 ----
    Xl = df_latih[FITUR_FORECAST]
    target = {
        "ipk": df_latih["ipk"],
        "lama_studi_semester": df_latih["lama_studi_tahun"] * 2,   # tahun -> semester
    }
    y_cls = (df_latih["status"] == "Tepat Waktu").astype(int)      # 1 = lulus tepat waktu

    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import accuracy_score, f1_score

    def rf_reg():
        return RandomForestRegressor(n_estimators=150, min_samples_leaf=5, n_jobs=-1, random_state=SEED)

    def rf_cls():
        return RandomForestClassifier(n_estimators=150, min_samples_leaf=5, n_jobs=-1, random_state=SEED)

    metrik = []
    model = {}
    for nama, y in target.items():
        a, b, c, d = train_test_split(Xl, y, test_size=0.30, random_state=SEED)
        m = rf_reg().fit(a, c)
        yp = m.predict(b)
        metrik.append({"target": nama, "MAE": round(mean_absolute_error(d, yp), 4),
                       "RMSE": round(float(np.sqrt(mean_squared_error(d, yp))), 4),
                       "R2": round(r2_score(d, yp), 4), "akurasi": np.nan, "F1": np.nan})
        model[nama] = rf_reg().fit(Xl, y)          # model akhir dilatih dengan seluruh data
    a, b, c, d = train_test_split(Xl, y_cls, test_size=0.30, random_state=SEED, stratify=y_cls)
    m = rf_cls().fit(a, c)
    yp = m.predict(b)
    metrik.append({"target": "lulus_tepat_waktu", "MAE": np.nan, "RMSE": np.nan, "R2": np.nan,
                   "akurasi": round(accuracy_score(d, yp), 4), "F1": round(f1_score(d, yp), 4)})
    model["lulus_tepat_waktu"] = rf_cls().fit(Xl, y_cls)
    tabel_metrik = pd.DataFrame(metrik)
    print("\nKualitas model forecasting (data uji 30% dari data praktikum 8):\n",
          tabel_metrik.to_string(index=False))
    simpan_csv(tabel_metrik, "T18_metrik_forecasting.csv")

    # ---- (d) Forecasting untuk mahasiswa pada file kedua ----
    p_ipk = np.clip(model["ipk"].predict(X), 0, 4)
    p_sem = model["lama_studi_semester"].predict(X)
    kelas = list(model["lulus_tepat_waktu"].classes_)
    p_tepat = model["lulus_tepat_waktu"].predict_proba(X)[:, kelas.index(1)]

    info = df_f[[c for c in ["nim", "gender", "prodi", "semester"] if c in df_f.columns]].copy()
    hasil = pd.concat([info, X.round(2)], axis=1)
    hasil["ipk"] = np.round(p_ipk, 2)
    hasil["lama_studi_semester"] = np.round(p_sem, 1)
    hasil["lulus_tepat_waktu"] = np.where(p_tepat >= 0.5, "Ya", "Tidak")
    hasil["peluang_tepat_waktu"] = np.round(p_tepat, 3)
    print("\nHASIL FORECASTING:\n", hasil.to_string(index=False))
    simpan_csv(hasil, "T19_forecasting_hasil.csv")

    # ---- (e) Grafik ----
    label = hasil["nim"].astype(str) if "nim" in hasil.columns else pd.Series(range(1, len(hasil) + 1)).astype(str)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    if len(hasil) <= 30:
        axes[0].bar(label, hasil["ipk"], color="#4C72B0")
        axes[0].set_ylim(0, 4)
        axes[1].bar(label, hasil["lama_studi_semester"], color="#DD8452")
        axes[1].axhline(8, color="red", ls="--", lw=1, label="8 semester (4 tahun)")
        axes[1].legend()
        warna = np.where(hasil["peluang_tepat_waktu"] >= 0.5, "#55A868", "#C44E52")
        axes[2].bar(label, hasil["peluang_tepat_waktu"], color=warna)
        axes[2].axhline(0.5, color="k", ls="--", lw=1)
        axes[2].set_ylim(0, 1)
        for ax in axes:
            ax.tick_params(axis="x", rotation=45, labelsize=8)
    else:   # bila banyak mahasiswa, tampilkan sebaran saja
        axes[0].hist(hasil["ipk"], bins=30, color="#4C72B0")
        axes[1].hist(hasil["lama_studi_semester"], bins=30, color="#DD8452")
        axes[2].hist(hasil["peluang_tepat_waktu"], bins=30, color="#55A868")
    axes[0].set_title("Prediksi IPK")
    axes[1].set_title("Prediksi lama studi (semester)")
    axes[2].set_title("Peluang lulus tepat waktu (hijau = Ya)")
    fig.suptitle("T20 - Hasil forecasting mahasiswa (file kedua)", fontsize=13)
    simpan(fig, "T20_forecasting.png")

    RINGKAS["forecast"] = dict(hasil=hasil, metrik=tabel_metrik, catatan=catatan,
                               n_imputasi=n_imputasi, luar=luar)


# ============================================================================
# TAHAP 6: LAPORAN KESIMPULAN
# ============================================================================
def tulis_laporan(df):
    judul("TAHAP 6 - LAPORAN KESIMPULAN")
    R = RINGKAS
    L = []
    L.append("LAPORAN KESIMPULAN - PRAKTIKUM 8 DATA MINING KOMPREHENSIF")
    L.append("=" * 66)

    L.append("\n1. DATA BERSIH")
    L.append(f"   Jumlah baris : {R['n_baris']}")
    L.append(f"   Jumlah kolom : {R['n_kolom']}")
    L.append("   Missing = 0 dan duplikat = 0 (lihat hasil/T06_data_bersih.csv).")

    L.append("\n2. K-MEANS")
    L.append(f"   Jumlah klaster terpilih : k = {R['k_opt']} (silhouette {R['silhouette_k']:.3f})")
    L.append(f"   Alasan                  : {R['alasan_k']}.")
    p = R["profil"]
    terbaik, terburuk = p["ipk"].idxmax(), p["ipk"].idxmin()
    L.append(f"   Klaster {terbaik} ber-IPK tertinggi ({p.loc[terbaik, 'ipk']:.2f}, lama studi "
             f"{p.loc[terbaik, 'lama_studi_tahun']:.2f} th); klaster {terburuk} terendah "
             f"({p.loc[terburuk, 'ipk']:.2f}, {p.loc[terburuk, 'lama_studi_tahun']:.2f} th).")

    L.append("\n3. APRIORI vs FP-GROWTH (min_support=0.10, lift>=1.0, confidence>=0.55)")
    L.append(f"   Apriori   : {R['n_iset_ap']} itemset, {R['n_rule_ap']} aturan")
    L.append(f"   FP-Growth : {R['n_iset_fp']} itemset, {R['n_rule_fp']} aturan")
    L.append(f"   Sama? itemset={R['sama_itemset']}, aturan={R['sama_rule']}. {R['banding']}")

    L.append("\n4. TIGA ATURAN ASOSIASI TERKUAT (berdasarkan lift)")
    if R["tiga_aturan"]:
        for i, r in enumerate(R["tiga_aturan"], 1):
            L.append(f"   {i}. {r['antecedents']}  ->  {r['consequents']}  "
                     f"(lift={r['lift']:.3f}, confidence={r['confidence']:.3f}, support={r['support']:.3f})")
    else:
        L.append("   Tidak ada aturan yang memenuhi ambang.")

    L.append("\n5. AKURASI MODEL PREDIKSI (data uji 30%)")
    for _, m in R["metrik"].iterrows():
        L.append(f"   {m['target']:<18}: MAE={m['MAE']:.4f}, RMSE={m['RMSE']:.4f}, R2={m['R2']:.4f}")

    L.append("\n6. FITUR PALING BERPENGARUH")
    kor = R["korelasi"]
    for nama, imp in R["importance"].items():
        top = imp.sort_values(ascending=False).head(3)
        L.append(f"   Target {nama}:")
        for f, v in top.items():
            arah = "positif" if kor.loc[f, nama] > 0 else "negatif"
            L.append(f"     - {f}: importance {v:.3f}, hubungan {arah} (Spearman {kor.loc[f, nama]:+.2f})")
    L.append("   Catatan: 'importance' menunjukkan besar kontribusi fitur dalam prediksi, "
             "sedangkan tanda korelasi menunjukkan arah hubungannya.")

    L.append("\n7. KESIMPULAN PERILAKU")
    mendukung_ipk, mendukung_cepat = [], []
    for f in FITUR_PERILAKU:
        if abs(kor.loc[f, "ipk"]) >= 0.10:
            mendukung_ipk.append(f"{f} ({'makin tinggi' if kor.loc[f, 'ipk'] > 0 else 'makin rendah'})")
        if abs(kor.loc[f, "lama_studi_tahun"]) >= 0.10:
            mendukung_cepat.append(f"{f} ({'makin rendah' if kor.loc[f, 'lama_studi_tahun'] > 0 else 'makin tinggi'})")
    L.append("   IPK tinggi cenderung terkait dengan: " + (", ".join(mendukung_ipk) or "-") + ".")
    L.append("   Lulus lebih cepat cenderung terkait dengan: " + (", ".join(mendukung_cepat) or "-") + ".")
    L.append("   Hubungan ini bersifat korelasi (bukan bukti sebab-akibat) dan berasal dari data simulasi.")
    L.append("   Rekomendasi: perkuat kehadiran dan jam belajar, batasi sosmed berlebih, jaga tidur "
             "cukup dan stres terkendali; pantau mahasiswa pada klaster ber-IPK rendah lebih awal.")

    if "forecast" in R:
        F = R["forecast"]
        L.append("\n8. FORECASTING MAHASISWA (file forecasting_mahasiswa.csv)")
        L.append("   Model Random Forest dilatih dari data bersih praktikum 8, memakai fitur yang setara "
                 "di kedua file:")
        for c in F["catatan"]:
            L.append(f"     - {c}")
        for _, m in F["metrik"].iterrows():
            if pd.notna(m["R2"]):
                L.append(f"   Kualitas {m['target']:<20}: MAE={m['MAE']:.3f}, RMSE={m['RMSE']:.3f}, R2={m['R2']:.3f}")
            else:
                L.append(f"   Kualitas {m['target']:<20}: akurasi={m['akurasi']:.3f}, F1={m['F1']:.3f}")
        L.append("   Hasil forecasting per mahasiswa:")
        for _, h in F["hasil"].iterrows():
            idm = h["nim"] if "nim" in h.index else "-"
            L.append(f"     {idm}: IPK {h['ipk']:.2f} | lama studi {h['lama_studi_semester']:.1f} semester "
                     f"| lulus tepat waktu: {h['lulus_tepat_waktu']} (peluang {h['peluang_tepat_waktu']:.2f})")
        L.append("   Catatan: file forecasting tidak memuat variabel stres, IPK semester lalu, dll. milik data latih, "
                 "sehingga hanya 4 fitur perilaku yang setara yang dipakai; akurasi sedikit di bawah model Tahap 4. "
                 "Nilai kuis/UTS/UAS pada file forecasting tidak dipakai karena data latih tidak memuatnya.")
        if F["n_imputasi"]:
            L.append(f"   {F['n_imputasi']} nilai kosong/absurd pada file forecasting diisi median data latih.")
        if F["luar"]:
            L.append(f"   Ada nilai di luar rentang data latih {F['luar']}; prediksi untuk kasus ini kurang andal.")

    if "skenario" in R:
        L.append("\nBONUS - PREDIKSI SKENARIO")
        for _, s in R["skenario"].iterrows():
            L.append(f"   {s['profil']:<16}: IPK {s['prediksi_ipk']:.2f}, lama studi "
                     f"{s['prediksi_lama_studi_tahun']:.2f} tahun")

    teks = "\n".join(L)
    with open(os.path.join(BASE, "laporan_kesimpulan.txt"), "w", encoding="utf-8") as f:
        f.write(teks + "\n")
    print(teks)
    print("\n   [simpan] laporan_kesimpulan.txt")


# ============================================================================
# MAIN
# ============================================================================
if __name__ == "__main__":
    df = baca_data()
    df = cleaning(df)
    df = clustering(df)
    asosiasi(df)
    prediksi(df)
    forecasting(df)
    tulis_laporan(df)
    print("\nSELESAI. Seluruh hasil ada di folder 'hasil/' dan 'laporan_kesimpulan.txt'.")
