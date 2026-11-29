
# Epileptic Seizure Detection using LSTM

**Nama:** Veby Novalisa

**NIM:** 2802552811

## 1. Introduction

Epilepsi merupakan gangguan neurologis yang menyebabkan kejang berulang akibat aktivitas listrik otak yang tidak normal. Aktivitas tersebut dapat direkam menggunakan EEG (Electroencephalography) dalam bentuk sinyal yang berubah sepanjang waktu.

Analisis rekaman EEG secara manual membutuhkan waktu dan ketelitian. Oleh karena itu, proyek ini menerapkan Long Short-Term Memory (LSTM) untuk mempelajari pola pada sinyal EEG dan mengklasifikasikannya ke dalam kategori seizure dan non-seizure.

## 2. Case Description

Proyek ini berfokus pada klasifikasi sinyal EEG ke dalam dua kategori, yaitu **seizure** dan **non-seizure**.

Dataset memiliki jumlah sampel seizure yang lebih sedikit dibandingkan non-seizure, dengan proporsi sekitar 20% dari keseluruhan data. Evaluasi model menggunakan precision, recall, dan F1-score untuk mengetahui kemampuan model dalam mengenali aktivitas kejang.

Model LSTM dibandingkan dengan Logistic Regression sebagai baseline untuk melihat perbedaan performa keduanya dalam mengklasifikasikan sinyal EEG.

## 3. Data Description

Dataset yang digunakan adalah **Epileptic Seizure Recognition**, yang diperoleh melalui [Kaggle](https://www.kaggle.com/datasets/yasserhessein/epileptic-seizure-recognition). Data asli berasal dari Andrzejak dkk. (2001), Bonn University.

| Informasi | Keterangan |
|---|---|
| Jumlah sampel | 11.500 |
| Fitur | 178 nilai sinyal EEG per sampel |
| Rekaman asli | 500 rekaman, masing-masing dipotong menjadi 23 bagian |
| Kelas asli | 5 kelas, masing-masing 2.300 sampel |

Label asli terdiri dari lima kelas: kelas 1 menunjukkan seizure, sedangkan kelas 2–5 menunjukkan kondisi non-seizure. Dalam proyek ini, kelas 1 dijadikan **seizure**, sementara kelas 2–5 digabungkan menjadi **non-seizure**.

Data dibagi berdasarkan rekaman asli menjadi 350 rekaman untuk training, 75 untuk validation, dan 75 untuk testing. Pembagian ini dilakukan agar segmen dari rekaman yang sama tidak tersebar ke beberapa subset dan menyebabkan data leakage.

**Preprocessing:**

- Normalisasi menggunakan z-score dengan mean dan standar deviasi yang dihitung dari data training.
- Bentuk input LSTM: `(jumlah sampel, 178, 1)`.
- Penggunaan class weight `balanced` untuk menangani ketidakseimbangan kelas.

## 4. Performance Analysis

Model LSTM menggunakan satu atau dua layer LSTM sesuai konfigurasi eksperimen, diikuti dropout dan satu neuron output dengan aktivasi sigmoid.

Training menggunakan optimizer Adam, binary cross-entropy loss, batch size 64, maksimum 50 epoch, dan early stopping dengan patience 5 berdasarkan validation loss. Seluruh eksperimen menggunakan random seed 42.

Enam konfigurasi diuji dengan variasi jumlah unit LSTM, jumlah layer, dropout, dan learning rate. Konfigurasi terbaik dipilih berdasarkan F1-score kelas seizure pada validation set. Test set tidak digunakan dalam pemilihan parameter.

**Perbandingan Konfigurasi**

![Perbandingan Konfigurasi](images/config_results.png)

Konfigurasi terbaik menggunakan **64 unit LSTM, 1 layer, dropout 0,3, dan learning rate 0,001**.

**Training Curves**

![Training Curves](images/training_curves.png)

Training berhenti pada epoch ke-23 melalui early stopping berdasarkan validation loss. Selama training, loss menurun dan accuracy mencapai sekitar 0,96–0,97. Meskipun tidak menunjukkan overfitting yang jelas, kurva training dan validation sempat mengalami fluktuasi pada beberapa epoch. Bobot model terbaik kemudian dipulihkan menggunakan `restore_best_weights=True`.

**Hasil Evaluasi pada Test Set**

| Class | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Non-seizure | 1,0000 | 0,9783 | 0,9890 |
| Seizure | 0,9200 | 1,0000 | 0,9583 |

**Accuracy:** 0,9826

**Confusion Matrix**

![Confusion Matrix](images/confusion_matrix.png)

**Perbandingan Model**

| Model | F1-score seizure (test) |
|---|---:|
| Logistic Regression | 0,3864 |
| **LSTM** | **0,9583** |

**Analisis Hasil:**

- LSTM menghasilkan F1-score seizure yang lebih tinggi dibandingkan Logistic Regression.
- Recall seizure mencapai 1,0000, yang berarti seluruh segmen seizure pada test set berhasil dikenali.
- Terdapat 30 segmen non-seizure yang salah diklasifikasikan sebagai seizure.
- F1-score validation dari enam konfigurasi berada pada rentang 0,913–0,932. Hasil test perlu ditafsirkan dengan hati-hati karena hanya menggunakan 75 rekaman, termasuk 15 rekaman seizure.

**Keterbatasan:**

Dataset hanya mencakup 500 rekaman dan tidak merepresentasikan 500 pasien independen. Kelas non-seizure juga mencakup beberapa kondisi perekaman yang berbeda. Selain itu, eksperimen hanya menggunakan satu random seed dan satu pembagian data. Model ini dikembangkan untuk keperluan akademik dan bukan sebagai alat diagnosis medis.

## 5. Coding

Implementasi lengkap tersedia dalam notebook `seizure_detection_lstm.ipynb`.

**Cara Menjalankan:**

1. Unduh dataset [Epileptic Seizure Recognition](https://www.kaggle.com/datasets/yasserhessein/epileptic-seizure-recognition) dari Kaggle.
2. Buka notebook menggunakan Google Colab.
3. Jalankan seluruh sel dan unggah file `Epileptic Seizure Recognition.csv` jika diminta.

GPU bersifat opsional, tetapi dapat membantu mempercepat proses training.

## References

- Andrzejak, R. G., et al. (2001). Indications of nonlinear deterministic and finite-dimensional structures in time series of brain electrical activity. *Physical Review E*, 64, 061907.
- Wu, Q., & Fokoue, E. (2017). Epileptic Seizure Recognition Data Set. UCI Machine Learning Repository.
