
# Epileptic Seizure Detection using LSTM

**Nama:** Veby Novalisa

**NIM:** 2802552811

## 1. Introduction

Epilepsi adalah gangguan neurologis yang menyebabkan kejang berulang akibat aktivitas listrik otak yang tidak normal. Aktivitas ini direkam menggunakan EEG (Electroencephalography) sebagai sinyal yang berubah sepanjang waktu. Memeriksa rekaman EEG secara manual membutuhkan waktu, sehingga diperlukan pendekatan otomatis. Karena sinyal EEG termasuk sequential data, LSTM dipilih untuk mempelajari pola urutan nilai sinyal tersebut.

## 2. Case Description

Proyek ini bertujuan mengklasifikasikan sinyal EEG menjadi dua kategori, yaitu **seizure** dan **non-seizure**.

Kelas seizure hanya mencakup sekitar 20% dari keseluruhan data, sehingga penggunaan akurasi saja dapat memberikan gambaran yang kurang tepat. Oleh karena itu, metrik utama yang digunakan adalah precision, recall, dan F1-score untuk kelas seizure. Model LSTM juga dibandingkan dengan Logistic Regression sebagai baseline.

## 3. Data Description

Dataset yang digunakan adalah **Epileptic Seizure Recognition** ([UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/388/epileptic+seizure+recognition)), yang diunduh melalui [Kaggle](https://www.kaggle.com/datasets/yasserhessein/epileptic-seizure-recognition). Data asli berasal dari penelitian Andrzejak dkk. (2001) di Bonn University.

| Informasi | Keterangan |
|---|---|
| Jumlah sampel | 11.500 |
| Fitur | 178 nilai sinyal EEG per sampel (1 detik rekaman) |
| Rekaman asli | 500 rekaman, masing-masing dipotong menjadi 23 bagian |
| Kelas asli | 5 kelas, masing-masing 2.300 sampel |

Label asli: 1 = seizure, 2 = area tumor, 3 = area otak sehat, 4 = mata tertutup, dan 5 = mata terbuka. Kelas 1 dikategorikan sebagai **seizure**, sedangkan kelas 2–5 sebagai **non-seizure**.

### Contoh Sinyal EEG per Kelas

<!-- Tambahkan gambar visualisasi sinyal EEG di sini -->

Data dibagi berdasarkan rekaman asli (350 train, 75 validation, dan 75 test) agar potongan dari rekaman yang sama tidak masuk ke train dan test sekaligus (*data leakage*). Setiap rekaman asli dipotong menjadi 23 bagian yang sangat mirip, sehingga pembagian secara acak berisiko menghasilkan evaluasi yang terlalu bagus.

### Preprocessing

- Normalisasi z-score, dengan mean dan standar deviasi dihitung hanya dari data train.
- Input LSTM berbentuk `(jumlah sampel, 178, 1)`, yaitu 178 time step dengan 1 nilai sinyal pada setiap step.
- Class weight `balanced` digunakan untuk menangani ketidakseimbangan kelas seizure yang hanya sekitar 20% dari data.

## 4. Performance Analysis

Model LSTM menggunakan satu atau dua layer LSTM (tergantung konfigurasi), dropout, dan satu neuron output dengan aktivasi sigmoid. Model dilatih menggunakan optimizer Adam dan loss binary cross-entropy, batch size 64, maksimum 50 epoch, serta early stopping dengan patience 5 untuk mengurangi risiko overfitting. Semua eksperimen menggunakan random seed 42.

Enam konfigurasi LSTM diuji berdasarkan jumlah unit, jumlah layer, dropout, dan learning rate. Konfigurasi terbaik dipilih berdasarkan F1-score kelas seizure pada validation set. Test set tidak digunakan dalam pemilihan parameter.

**Konfigurasi terbaik:** 64 unit, 1 layer, dropout 0,3, learning rate 0,001.

### Kurva Training

<!-- Tambahkan gambar kurva training di sini -->

Loss turun cepat di awal lalu stabil di kisaran 0,1, sementara accuracy meningkat hingga sekitar 0,96–0,97. Training berhenti pada epoch 23 melalui early stopping, dengan bobot terbaik dikembalikan. Tidak terlihat tanda overfitting yang jelas.

### Hasil pada Test Set

| Class | Precision | Recall | F1-score |
|---|---:|---:|---:|
| non-seizure | 1,0000 | 0,9783 | 0,9890 |
| seizure | 0,9200 | 1,0000 | 0,9583 |

**Accuracy:** 0,9826

### Confusion Matrix

<!-- Tambahkan gambar confusion matrix di sini -->

### Perbandingan Model

| Model | F1-score seizure (test) |
|---|---:|
| Logistic Regression | 0,3864 |
| **LSTM** | **0,9583** |

### Analisis

- LSTM memperoleh hasil lebih baik dibandingkan Logistic Regression yang tidak secara khusus memodelkan hubungan temporal pada sinyal EEG.
- Seluruh segmen seizure pada test set berhasil dikenali (recall 1,00), tetapi terdapat 30 segmen non-seizure yang salah diklasifikasikan sebagai seizure.
- Selisih antar konfigurasi relatif kecil (F1 validation 0,913–0,932). Selain itu, test set hanya mencakup 75 rekaman asli, dengan 15 rekaman seizure, sehingga hasil perlu ditafsirkan dengan hati-hati.

**Keterbatasan:** Data berasal dari 500 rekaman, bukan 500 pasien independen. Kelas non-seizure juga mencakup beberapa kondisi perekaman yang berbeda. Eksperimen hanya menggunakan satu seed dan satu pembagian data. Proyek ini bersifat akademik dan bukan alat diagnosis medis.

## 5. Coding

Kode lengkap tersedia pada file `seizure_detection_lstm.ipynb`.

Untuk menjalankan notebook:

1. Unduh dataset dari Kaggle.
2. Buka notebook menggunakan Google Colab.
3. Jalankan semua sel dan upload file CSV saat diminta.

## References

- Andrzejak, R. G., et al. (2001). Indications of nonlinear deterministic and finite-dimensional structures in time series of brain electrical activity. *Physical Review E*, 64, 061907.
- Wu, Q., & Fokoue, E. (2017). *Epileptic Seizure Recognition Data Set*. UCI Machine Learning Repository.
