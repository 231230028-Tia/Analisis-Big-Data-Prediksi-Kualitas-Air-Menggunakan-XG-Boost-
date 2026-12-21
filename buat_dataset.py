import numpy as np
import pandas as pd

generator = np.random.default_rng(42)

tanggal = pd.date_range("2021-01-01", "2025-12-31", freq="D")
jumlah_hari = len(tanggal)
hari_ke = tanggal.dayofyear.values
tahun = tanggal.year.values

if jumlah_hari != 1826:
    raise ValueError(f"Jumlah hari seharusnya 1826, hasilnya {jumlah_hari}")


def proses_ar1(phi, sigma, panjang):
    nilai = np.zeros(panjang)
    galat = generator.normal(0.0, sigma, panjang)
    nilai[0] = galat[0] / np.sqrt(1 - phi ** 2)
    for t in range(1, panjang):
        nilai[t] = phi * nilai[t - 1] + galat[t]
    return nilai


# musim hujan puncaknya sekitar akhir Desember, kemarau sekitar pertengahan Agustus
indeks_hujan = (0.5 + 0.5 * np.cos(2 * np.pi * (hari_ke - 355) / 365)) ** 1.3
indeks_kemarau = np.exp(-0.5 * ((hari_ke - 228) / 32.0) ** 2)

faktor_kemarau_tahunan = {2021: 0.9, 2022: 0.7, 2023: 1.3, 2024: 1.0, 2025: 1.1}
kekuatan_kemarau = np.array([faktor_kemarau_tahunan[t] for t in tahun])

# lonjakan acak yang lebih sering terjadi di musim hujan lalu meluruh bertahap
peluang_lonjakan = 0.015 + 0.075 * indeks_hujan
kejutan = (generator.random(jumlah_hari) < peluang_lonjakan) * generator.gamma(2.0, 0.45, jumlah_hari)
lonjakan = np.zeros(jumlah_hari)
for t in range(1, jumlah_hari):
    lonjakan[t] = 0.72 * lonjakan[t - 1] + kejutan[t]
lonjakan_relatif = np.clip(lonjakan / 2.5, 0, 1)

galat_kekeruhan = proses_ar1(0.85, 0.16, jumlah_hari)
kekeruhan = np.exp(np.log(42) + 0.55 * indeks_hujan + 0.55 * lonjakan + galat_kekeruhan)
kekeruhan = np.clip(kekeruhan, 20, 350)

galat_salinitas = proses_ar1(0.92, 0.10, jumlah_hari)
salinitas_normal = np.exp(np.log(0.04) + 0.45 * galat_salinitas)
intrusi_asin = 2.6 * indeks_kemarau * kekuatan_kemarau * np.exp(0.40 * galat_salinitas)
tahap_intrusi = np.clip((indeks_kemarau - 0.10) / 0.35, 0, 1)
salinitas = np.clip(salinitas_normal + intrusi_asin * tahap_intrusi, 0.01, 3.5)

galat_tds = proses_ar1(0.85, 4.0, jumlah_hari)
tds = 45 + 430 * salinitas * (1 + generator.normal(0, 0.05, jumlah_hari)) + 18 * indeks_hujan
tds = np.clip(tds + galat_tds + generator.normal(0, 3, jumlah_hari), 40, 1500)

galat_warna = proses_ar1(0.80, 5.0, jumlah_hari)
warna = np.clip(28 + 0.50 * kekeruhan + 10 * indeks_hujan + galat_warna, 30, 200)

galat_tss = proses_ar1(0.75, 5.0, jumlah_hari)
tss = np.clip(8 + 0.50 * kekeruhan + galat_tss, 15, 180)

galat_ph = proses_ar1(0.80, 0.05, jumlah_hari)
ph = 6.85 - 0.25 * indeks_hujan - 0.95 * lonjakan_relatif + 0.38 * salinitas + galat_ph
ph = np.clip(ph, 5.5, 8.0)

data = pd.DataFrame({
    "Tanggal": tanggal.strftime("%Y-%m-%d"),
    "Kekeruhan": kekeruhan,
    "pH": ph,
    "Warna": warna,
    "TSS": tss,
    "TDS": tds,
    "Salinitas": salinitas,
})

# TSS, TDS, dan salinitas diambil 2 kali sehari, sedangkan kekeruhan, pH, dan warna 8 kali sehari;
# kolom di sini adalah nilai harian (rata-rata pengambilan sampel dalam sehari)
# sekitar 1,5 persen nilai tiap kolom dikosongkan secara acak
for kolom in ["Kekeruhan", "pH", "Warna", "TSS", "TDS", "Salinitas"]:
    data.loc[generator.random(jumlah_hari) < 0.015, kolom] = np.nan

data = data.round(2)

# parameter bulanan hanya diukur sekali sebulan, sehingga hanya terisi pada satu hari tiap bulan
urutan_hari = pd.Series(np.arange(jumlah_hari))
hari_pengambilan = np.array([
    grup.values[generator.integers(0, len(grup))]
    for _, grup in urutan_hari.groupby([tahun, tanggal.month.values])
])

tekanan_air = (kekeruhan - kekeruhan.mean()) / kekeruhan.std()
z = tekanan_air[hari_pengambilan]
n_bulan = len(hari_pengambilan)

suhu = np.clip(29.2 - 0.9 * indeks_hujan[hari_pengambilan] + generator.normal(0, 0.4, n_bulan), 26.5, 31.5)
besi = np.exp(np.log(1.1) + 0.25 * z + generator.normal(0, 0.2, n_bulan))
mangan = np.exp(np.log(0.14) + 0.20 * z + generator.normal(0, 0.25, n_bulan))
oksigen_terlarut = np.clip(6.0 - 0.45 * (suhu - 28) - 0.25 * z + generator.normal(0, 0.3, n_bulan), 3.5, 8.0)
tembaga = np.exp(np.log(0.012) + generator.normal(0, 0.5, n_bulan))
alum = 14 + 0.16 * kekeruhan[hari_pengambilan] + generator.normal(0, 2.5, n_bulan)
nitrat = np.exp(np.log(0.55) + 0.15 * z + generator.normal(0, 0.25, n_bulan))
nitrit = np.exp(np.log(0.012) + 0.10 * z + generator.normal(0, 0.4, n_bulan))

parameter_bulanan = {
    "Suhu": (suhu, 1),
    "Besi": (besi, 2),
    "Mangan": (mangan, 3),
    "DO": (oksigen_terlarut, 2),
    "Tembaga": (tembaga, 3),
    "Alum": (alum, 2),
    "Nitrat": (nitrat, 2),
    "Nitrit": (nitrit, 3),
}
for nama, (nilai, desimal) in parameter_bulanan.items():
    data[nama] = np.nan
    data.loc[hari_pengambilan, nama] = np.round(nilai, desimal)

data.to_csv("dataset_sungai_kapuas_5tahun.csv", index=False)

print("Jumlah baris:", len(data))
print("Jumlah kolom:", data.shape[1])
print("Persentase nilai kosong per kolom:")
print((data.drop(columns="Tanggal").isna().mean() * 100).round(2))
print(data.describe().round(3).T)
