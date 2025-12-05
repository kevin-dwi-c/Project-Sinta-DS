import pandas as pd
import os

def filter_sinta_data():
    # --- KONFIGURASI FILE ---
    # File Master (Database lengkap SINTA yang ingin disaring)
    # Pastikan file ini ada di folder yang sama, atau ubah namanya jika berbeda
    master_file = 'data_sinta_base.csv' 
    
    # File Filter (Daftar kampus yang ingin diambil)
    filter_file = 'daftar_kampus_top.csv'
    
    # Nama file output
    output_file = 'data_sinta_top_filtered.csv'

    # --- 1. CEK KETERSEDIAAN FILE ---
    if not os.path.exists(master_file):
        print(f"[Error] File master '{master_file}' tidak ditemukan.")
        print("Pastikan Anda memiliki file database SINTA utama untuk difilter.")
        return

    if not os.path.exists(filter_file):
        print(f"[Error] File filter '{filter_file}' tidak ditemukan.")
        return

    # --- 2. MEMBACA DATA ---
    try:
        print(f"Membaca data master dari: {master_file}...")
        df_sinta = pd.read_csv(master_file)
        print(f"-> Total data master: {len(df_sinta)} baris")
        
        print(f"Membaca daftar filter dari: {filter_file}...")
        # Menggunakan delimiter ';' karena format file Anda seperti itu
        df_top = pd.read_csv(filter_file, sep=';')
        print(f"-> Total data filter: {len(df_top)} baris")
        
    except Exception as e:
        print(f"[Error] Gagal membaca file: {e}")
        return

    # --- 3. PROSES FILTERING ---
    print("\nSedang memproses filter...")

    # Langkah A: Normalisasi Nama (Huruf kecil & hapus spasi berlebih) agar pencocokan akurat
    # Kita buat kolom sementara 'Match_Key'
    df_sinta['Match_Key'] = df_sinta['Nama_PT'].astype(str).str.lower().str.strip()
    
    # Ambil kolom 'Nama Perguruan Tinggi' dari file CSV filter
    filter_names = df_top['Nama Perguruan Tinggi'].astype(str).str.lower().str.strip().unique()
    
    # Langkah B: Lakukan Penyaringan
    # Ambil baris di df_sinta yang 'Match_Key'-nya ada di dalam daftar 'filter_names'
    df_filtered = df_sinta[df_sinta['Match_Key'].isin(filter_names)].copy()
    
    # Hapus kolom bantuan 'Match_Key' agar hasil bersih
    df_filtered.drop(columns=['Match_Key'], inplace=True)

    # --- 4. MENYIMPAN HASIL ---
    if not df_filtered.empty:
        df_filtered.to_csv(output_file, index=False)
        print(f"\n[SUKSES] Data berhasil difilter!")
        print(f"File disimpan sebagai: {output_file}")
        print(f"Jumlah data tersimpan: {len(df_filtered)} baris")
        
        # Info tambahan
        found_pct = (len(df_filtered) / len(filter_names)) * 100
        print(f"Statistik: Dari {len(filter_names)} kampus di daftar top, ditemukan {len(df_filtered)} data di database SINTA ({found_pct:.1f}%).")
    else:
        print("\n[PERINGATAN] Hasil filter kosong. Tidak ada nama kampus yang cocok.")
        print("Cek kembali apakah nama kolom dan isi datanya sesuai.")

if __name__ == "__main__":
    filter_sinta_data()