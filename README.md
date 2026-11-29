
# Epileptic Seizure Detection using LSTM

**Nama:** Veby Novalisa

**NIM:** 2802552811

## 1. Introduction

Epilepsi adalah gangguan neurologis yang menyebabkan kejang berulang akibat aktivitas listrik otak yang tidak normal. Aktivitas ini direkam menggunakan EEG (Electroencephalography) sebagai sinyal yang berubah sepanjang waktu. Memeriksa rekaman EEG secara manual membutuhkan waktu, sehingga diperlukan pendekatan otomatis. Karena sinyal EEG adalah sequential data, LSTM dipilih untuk mempelajari pola urutan nilai sinyal tersebut.

## 2. Case Description

Proyek ini mengklasifikasikan sinyal EEG menjadi dua kategori: **seizure** dan **non-seizure**.

Kelas seizure hanya sekitar 20% dari data, sehingga akurasi saja bisa menyesatkan. Metrik utama yang digunakan adalah precision, recall, dan F1-score untuk kelas seizure. Model LSTM dibandingkan dengan baseline Logistic Regression.

## 3. Data Description

Dataset: **Epileptic Seizure Recognition** (diperoleh melalui [Kaggle](https://www.kaggle.com/datasets/yasserhessein/epileptic-seizure-recognition)). Data asli berasal dari Andrzejak dkk. (2001), Bonn University.

| Informasi | Keterangan |
|---|---|
| Jumlah sampel | 11.500 |
| Fitur | 178 nilai sinyal EEG per sampel (1 detik rekaman) |
| Rekaman asli | 500 rekaman, masing-masing dipotong menjadi 23 bagian |
| Kelas asli | 5 kelas, masing-masing 2.300 sampel |

Label asli: 1 = seizure, 2 = area tumor, 3 = area otak sehat, 4 = mata tertutup, 5 = mata terbuka. Kelas 1 dijadikan **seizure**, sedangkan kelas 2–5 dijadikan **non-seizure**.

### Contoh Sinyal EEG per Kelas

![Contoh Sinyal EEG per Kelas](images/eeg_signals.png)

Data dibagi **per rekaman** (350 train, 75 validation, 75 test) agar potongan dari rekaman yang sama tidak masuk ke train dan test sekaligus (data leakage). Setiap rekaman asli dipotong menjadi 23 bagian yang sangat mirip, sehingga jika dibagi secara acak, hasil evaluasi bisa terlihat terlalu bagus.

**Preprocessing:**

- Normalisasi z-score, dengan mean dan standar deviasi dihitung hanya dari data train.
- Input LSTM berbentuk `(jumlah sampel, 178, 1)`, yaitu 178 time step dengan 1 nilai sinyal pada tiap step.
- Class weight `balanced` untuk menangani kelas seizure yang hanya 20% dari data.

## 4. Performance Analysis

Model LSTM terdiri dari satu atau dua layer LSTM (tergantung konfigurasi), dropout, dan satu neuron output dengan aktivasi sigmoid. Model dilatih dengan optimizer Adam dan loss binary cross-entropy, batch size 64, maksimum 50 epoch, serta early stopping (memantau validation loss, patience 5) agar training berhenti sebelum overfitting. Semua eksperimen memakai random seed 42.

Enam konfigurasi LSTM dicoba (jumlah unit, jumlah layer, dropout, dan learning rate), dan konfigurasi dipilih berdasarkan F1-score seizure pada validation set. Test set tidak dipakai untuk memilih parameter.

### Perbandingan Konfigurasi

![Perbandingan Konfigurasi](images/configuration_comparison.png)

Konfigurasi terbaik: **64 unit, 1 layer, dropout 0,3, learning rate 0,001**.

### Kurva Training

![Kurva Training](images/training_curves.png)

Loss turun cepat di awal lalu stabil di kisaran 0,1, dan accuracy naik hingga sekitar 0,96–0,97. Training berhenti di epoch 23 oleh early stopping, dan bobot terbaik dikembalikan. Tidak terlihat tanda overfitting yang jelas.

### Hasil pada Test Set

| Class | Precision | Recall | F1-score |
|---|---:|---:|---:|
| non-seizure | 1,0000 | 0,9783 | 0,9890 |
| seizure | 0,9200 | 1,0000 | 0,9583 |

**Accuracy:** 0,9826.

### Confusion Matrix

![Confusion Matrix](images/confusion_matrix.png)

### Perbandingan Model

| Model | F1-score seizure (test) |
|---|---:|
| Logistic Regression | 0,3864 |
| **LSTM** | **0,9583** |

**Analisis:**

- LSTM jauh lebih baik daripada Logistic Regression, yang tidak secara khusus memodelkan hubungan temporal pada sinyal EEG.
- Seluruh segmen seizure pada test set berhasil dikenali (recall 1,00), tetapi terdapat 30 segmen non-seizure yang salah diklasifikasikan sebagai seizure.
- Selisih antar konfigurasi kecil (F1 validation 0,913–0,932), dan test set hanya berisi 75 rekaman (15 di antaranya seizure), sehingga hasil ini perlu ditafsirkan dengan hati-hati.

**Keterbatasan:** Data berasal dari 500 rekaman (bukan pasien independen), kelas non-seizure mencampur beberapa kondisi perekaman, dan hanya digunakan satu seed dan satu pembagian data. Proyek ini bersifat akademik dan bukan alat diagnosis medis.

## 5. Coding

Kode lengkap tersedia pada file `seizure_detection_lstm.ipynb`.

**Cara menjalankan:**

1. Unduh dataset dari Kaggle.
2. Buka notebook di Google Colab. GPU bersifat opsional, tetapi dapat mempercepat training.
3. Jalankan semua sel dan upload file CSV saat diminta.

## References

- Andrzejak, R. G., et al. (2001). Indications of nonlinear deterministic and finite-dimensional structures in time series of brain electrical activity. *Physical Review E*, 64, 061907.
- Wu, Q., & Fokoue, E. (2017). Epileptic Seizure Recognition Data Set. UCI Machine Learning Repository.
