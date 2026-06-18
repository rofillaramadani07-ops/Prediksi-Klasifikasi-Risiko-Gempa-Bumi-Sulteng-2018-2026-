# =========================================================
# STUDI KASUS: PREDIKSI MAGNITUDO DAN KLASIFIKASI RISIKO
# GEMPA BUMI PROVINSI SULAWESI TENGAH (DATA 2018 - 2026)
# =========================================================

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import r2_score, accuracy_score, classification_report

# =========================================================
# 1. MEMBACA DATASET
# =========================================================

folder_downloads = os.path.join(os.path.expanduser("~"), "Downloads")
file_nama = 'Data set gempa 2018-2026.xlsx'
file_path = os.path.join(folder_downloads, file_nama)

try:
    df = pd.read_excel(file_path, skiprows=2)
    df.columns = df.columns.str.strip()
    print("[Sistem] Dataset berhasil dimuat!")
except Exception as e:
    print(f"[Sistem Error] Gagal membaca file: {e}")
    exit()

# =========================================================
# 2. PREPROCESSING DATA
# =========================================================

le_risiko = LabelEncoder()
df['Risiko_Encoded'] = le_risiko.fit_transform(df['Tingkat Risiko'])

fitur_input = ['Magnitudo', 'Kedalaman (km)', 'Jarak ke Sesar (km)', 'Kepadatan Penduduk']
fitur_reg = ['Kedalaman (km)', 'Jarak ke Sesar (km)', 'Kepadatan Penduduk']

# =========================================================
# 3. PREDIKSI (REGRESI LINEAR)
# =========================================================

print("\n===== ANALISIS 1: PREDIKSI MAGNITUDO (REGRESI LINEAR) =====")

X_reg = df[fitur_reg]
y_reg = df['Magnitudo']

X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(X_reg, y_reg, test_size=0.2, random_state=42)

model_reg = LinearRegression().fit(X_train_r, y_train_r)
print(f"Akurasi Prediksi (R2 Score): {r2_score(y_test_r, model_reg.predict(X_test_r)):.2f}")

# =========================================================
# 4. KLASIFIKASI (RANDOM FOREST CLASSIFIER)
# =========================================================

print("\n===== ANALISIS 2: KLASIFIKASI TINGKAT RISIKO =====")

X_cls = df[fitur_input]
y_cls = df['Risiko_Encoded']

X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(X_cls, y_cls, test_size=0.2, random_state=42)

model_rf = RandomForestClassifier(n_estimators=100, random_state=42).fit(X_train_c, y_train_c)
y_pred_cls = model_rf.predict(X_test_c)

print(f"Akurasi Klasifikasi : {accuracy_score(y_test_c, y_pred_cls):.2f}")
print("\nLaporan Klasifikasi:\n")
print(classification_report(y_test_c, y_pred_cls, zero_division=0))

# =========================================================
# 5. VISUALISASI
# =========================================================

plt.figure(figsize=(10, 6))
plt.scatter(df['Magnitudo'], df['Kedalaman (km)'], c=df['Risiko_Encoded'], cmap='viridis', edgecolors='k')
plt.title('Visualisasi Analisis: Prediksi Magnitudo & Klasifikasi Risiko')
plt.xlabel('Magnitudo')
plt.ylabel('Kedalaman (km)')
plt.colorbar(label='Tingkat Risiko')
plt.grid(True, linestyle='--', alpha=0.6)
plt.show()