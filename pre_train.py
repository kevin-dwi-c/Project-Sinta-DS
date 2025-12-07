import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib  # Ditambahkan untuk export model
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

# --- KONFIGURASI ---
FILE_CSV = 'data_sinta_final_new_filter.csv'
TARGET_KAMPUS = 'pembangunan nasional veteran yogyakarta'
OUTPUT_MODEL_FILE = 'sinta_model_v1.pkl' # Nama file output

def print_header(title):
    print(f"\n{'='*70}")
    print(f" {title.upper()}")
    print(f"{'='*70}")

def main():
    # =================================================================
    # 1. LOAD & AUTOMATIC FEATURE DETECTION
    # =================================================================
    print_header("1. PERSIAPAN DATA & DETEKSI FITUR OTOMATIS")
    
    try:
        # Pastikan file CSV tersedia atau ganti path sesuai lokasi Anda
        df = pd.read_csv(FILE_CSV)
        
        # Kolom Metadata (Bukan Fitur) yang harus dibuang dari training
        metadata_cols = ['SINTA_ID', 'Nama_PT', 'Cluster', 'Profile_Link', 'key_name', 'is_Mandiri']
        
        # Normalisasi Nama Kampus
        df['key_name'] = df['Nama_PT'].astype(str).str.lower().str.strip()
        
        # Buat Label Target (1 = Mandiri, 0 = Bukan)
        if 'Cluster' in df.columns:
            df['is_Mandiri'] = df['Cluster'].apply(lambda x: 1 if str(x).strip() == 'Cluster Mandiri' else 0)
        else:
            print("[ERROR] Kolom 'Cluster' tidak ditemukan.")
            return

        # --- LOGIKA DETEKSI SELURUH KOLOM ---
        # Ambil semua kolom yang ada di CSV, kecuali metadata
        all_columns = df.columns.tolist()
        feature_cols = [col for col in all_columns if col not in metadata_cols]
        
        print(f"[*] Total Kolom di CSV : {len(all_columns)}")
        print(f"[*] Fitur Terdeteksi   : {len(feature_cols)} Fitur")
        print(f"    (Contoh: {feature_cols[:5]} ... {feature_cols[-5:]})")
        
        # Cleaning Data Numerik untuk SELURUH fitur
        print("[*] Membersihkan format angka pada seluruh fitur...")
        for col in feature_cols:
            # Hapus titik ribuan, ubah ke angka, isi NaN dengan 0
            df[col] = df[col].astype(str).str.replace('.', '', regex=False)
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)

    except Exception as e:
        print(f"[ERROR] Gagal memproses data: {e}")
        return

    # =================================================================
    # 2. DATA SPLITTING
    # =================================================================
    
    # Ambil Data UPNVYK (Target)
    upn_row = df[df['key_name'].str.contains(TARGET_KAMPUS)]
    
    if upn_row.empty:
        print(f"[!] Kampus target '{TARGET_KAMPUS}' tidak ditemukan.")
        # Lanjut training tanpa memisahkan UPN jika tidak ketemu (opsional)
    
    # Pisahkan UPN dari data latih agar murni sebagai data uji (jika ada)
    X_full = df[feature_cols]
    y_full = df['is_Mandiri']
    
    if not upn_row.empty:
        X_train_data = X_full.drop(upn_row.index)
        y_train_data = y_full.drop(upn_row.index)
    else:
        X_train_data = X_full
        y_train_data = y_full

    # Split Train/Test
    X_train, X_test, y_train, y_test = train_test_split(
        X_train_data, y_train_data, test_size=0.3, random_state=42, stratify=y_train_data
    )
    
    # Scaling (Penting karena rentang angka 'Score' dan 'AI1' beda jauh)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print_header("2. HASIL PELATIHAN AI (Random Forest)")
    
    # Menggunakan seluruh fitur untuk melatih model
    model = RandomForestClassifier(n_estimators=200, random_state=42, class_weight='balanced', max_depth=15)
    model.fit(X_train_scaled, y_train)
    
    # Evaluasi
    y_pred = model.predict(X_test_scaled)
    acc = model.score(X_test_scaled, y_test)
    
    print(f"Akurasi Model pada Data Uji: {acc*100:.2f}%")
    print("\nLaporan Klasifikasi:")
    print(classification_report(y_test, y_pred, target_names=['Non-Mandiri', 'Mandiri']))

    # =================================================================
    # 4. FEATURE IMPORTANCE (ANALISIS PENENTU UTAMA)
    # =================================================================
    print_header("3. APA YANG MEMBUAT SEBUAH KAMPUS JADI MANDIRI?")
    
    # Mengurutkan fitur berdasarkan pengaruhnya
    feat_importances = pd.Series(model.feature_importances_, index=feature_cols)
    top_features = feat_importances.sort_values(ascending=False).head(10)
    
    print("10 Indikator Paling Menentukan (Dari yang paling vital):")
    print(top_features.to_string())
    print("\n*Catatan: Fitur di atas adalah 'kunci rahasia' untuk naik klaster.")

    # =================================================================
    # 5. PREDIKSI UPN & GAP ANALYSIS MENDALAM
    # =================================================================
    if not upn_row.empty:
        print_header("4. ANALISIS POSISI UPN 'VETERAN' YOGYAKARTA")
        
        upn_X = upn_row[feature_cols]
        upn_X_scaled = scaler.transform(upn_X)
        
        probabilitas = model.predict_proba(upn_X_scaled)[0][1] * 100
        
        print(f"NAMA KAMPUS        : {upn_row['Nama_PT'].values[0]}")
        print(f"PELUANG KE MANDIRI : {probabilitas:.2f}%")
        
        status = "BERPOTENSI BESAR" if probabilitas >= 50 else "BELUM CUKUP KUAT"
        print(f"STATUS AI          : {status}")

        print("\n--- PERBANDINGAN: UPN vs RATA-RATA KAMPUS MANDIRI ---")
        print("Fokus pada indikator yang paling berpengaruh saja:")
        
        df_mandiri_real = df[df['is_Mandiri'] == 1]
        
        print(f"\n{'INDIKATOR (FITUR)':<25} | {'NILAI UPN':<15} | {'RATA-RATA MANDIRI':<18} | {'GAP (KEKURANGAN)':<18}")
        print("-" * 85)
        
        # Tampilkan Gap hanya untuk 10 Fitur Teratas (Top 10 Feature Importance)
        for col in top_features.index:
            val_upn = upn_row[col].values[0]
            val_mandiri = df_mandiri_real[col].mean()
            gap = val_mandiri - val_upn
            
            # Format tampilan biar rapi
            str_upn = f"{val_upn:,.2f}"
            str_mandiri = f"{val_mandiri:,.2f}"
            str_gap = f"{gap:,.2f}"
            
            print(f"{col:<25} | {str_upn:<15} | {str_mandiri:<18} | {str_gap:<18}")

        print("\n" + "="*70)
        print(" KESIMPULAN STRATEGIS")
        print("="*70)
        print("1. Tabel di atas menunjukkan 'Lubang Kinerja' terbesar Anda.")
        print("2. Jangan perbaiki semua hal sekaligus. Fokuslah pada 'Gap' di indikator paling atas.")
        print("3. Jika 'Sinta_Score_3Yr' atau 'Sinta_Score_Overall' adalah yang teratas,")
        print("   itu artinya akumulasi poin dari Authors dan Departments adalah kunci mutlak.")

    print_header("5. EKSPOR MODEL")
    
    model_data = {
        'model': model,
        'scaler': scaler,
        'features': feature_cols
    }
    
    try:
        joblib.dump(model_data, OUTPUT_MODEL_FILE)
        print(f"[SUKSES] Model berhasil diekspor ke file: {OUTPUT_MODEL_FILE}")
        print("[INFO] Pindahkan file ini ke folder aplikasi Streamlit Anda.")
    except Exception as e:
        print(f"[ERROR] Gagal menyimpan model: {e}")

if __name__ == "__main__":
    main()