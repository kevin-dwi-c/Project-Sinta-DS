import requests
from bs4 import BeautifulSoup
import pandas as pd
import time
from tqdm import tqdm
import re

# --- Helper Function ---
def clean_value(text):
    """Membersihkan angka '0,694' atau '1.000' menjadi float 0.694 atau 1000.0"""
    if text is None:
        return 0.0
    # Ganti koma desimal Indonesia dengan titik
    # Hapus titik ribuan
    cleaned = text.strip().replace(".", "").replace(",", ".")
    return pd.to_numeric(cleaned, errors='coerce')

def scrape_cluster_metrics(profile_url):
    """
    Mengambil data METRIK KLASTER dari tab 'matricscluster2025'.
    (Versi perbaikan bug selector)
    """
    metrics_url = profile_url + "/?view=matricscluster2025"
    
    try:
        response = requests.get(metrics_url, timeout=15)
        soup = BeautifulSoup(response.text, 'html.parser')
        
        metrics_data = {}
        
        # 1. Ekstrak Klaster (Target Variable)
        cluster_tag = soup.select_one("h5.text-center.text-warning")
        if cluster_tag:
            cluster_text = cluster_tag.text.strip().replace('"', '')
            metrics_data['Cluster'] = cluster_text.replace("Affiliation Cluster is ", "")
        else:
            metrics_data['Cluster'] = "Tidak Terklaster"
            
        # 2. Ekstrak Semua Metrik (Features)
        has_metrics = False
        for row in soup.select("table tbody tr"):
            code_tag = row.find("th", {"scope": "row"})
            
            if code_tag:
                code = code_tag.text.strip() # Misal: "AI1", "KI1"
                
                # --- PERBAIKAN BUG DI SINI ---
                # Selector lama (salah) menggunakan select_one dengan nth-of-type
                
                # Selector baru (benar):
                # 1. Pilih SEMUA <td> dengan class yang relevan
                value_tags = row.select("td.matriks-score-3yr.text-center")
                
                # 2. Cek apakah list-nya tidak kosong
                if value_tags: 
                    # 3. Ambil elemen PERTAMA dari list (ini adalah kolom 'Value')
                    value_tag = value_tags[0] 
                    
                    value = clean_value(value_tag.text)
                    metrics_data[code] = value
                    has_metrics = True # Tandai bahwa kita menemukan setidaknya satu metrik
                # --- AKHIR PERBAIKAN ---

        # Cek jika PT punya klaster tapi tidak ada tabel metrik
        if not has_metrics and metrics_data['Cluster'] != "Tidak Terklaster":
            # Peringatan ini sekarang hanya akan muncul untuk PT yang BENAR-BENAR
            # tidak punya tabel metrik (seperti ID 2053 dari log Anda sebelumnya)
            print(f"Peringatan (Asli): {metrics_url} punya klaster '{metrics_data['Cluster']}' tapi tidak ada data metrik.")
            return None # Kembalikan None agar ditandai 'Gagal Scrape'

        # Jika tidak punya klaster DAN tidak punya metrik, itu normal
        if not has_metrics and metrics_data['Cluster'] == "Tidak Terklaster":
             return None # Kita tidak butuh data PT yang tidak terklaster

        return metrics_data
        
    except requests.exceptions.RequestException as e:
        print(f"Gagal koneksi ke {metrics_url}: {e}")
        return None
    except Exception as e:
        print(f"Gagal parse {metrics_url}: {e}")
        return None

# --- Main Execution ---
if __name__ == "__main__":
    print("Memulai Tahap 2 (Versi Perbaikan Bug): Scraping 'Metrics Cluster'...")
    
    try:
        # Membaca file CSV yang Anda unggah
        base_df = pd.read_csv("data_sinta_top_complete.csv")
    except FileNotFoundError:
        print("Error: 'data_sinta_base.csv' tidak ditemukan. Pastikan file ada di folder yang sama.")
        exit()

    print(f"Ditemukan {len(base_df)} PT untuk dilengkapi datanya...")
    
    all_data = []
    
    # Loop semua baris di data_sinta_base.csv
    for index, row in tqdm(base_df.iterrows(), total=base_df.shape[0], desc="Scraping Halaman Metrik"):
        profile_url = row['Profile_Link']
        
        if not profile_url or not isinstance(profile_url, str) or not profile_url.startswith('http'):
            # print(f"Link tidak valid di baris {index}, dilewati: {profile_url}")
            continue

        base_data = row.to_dict()
        metrics = scrape_cluster_metrics(profile_url)
        
        if metrics:
            base_data.update(metrics)
            all_data.append(base_data)
        else:
            base_data['Cluster'] = "Gagal Scrape / Non-Aktif"
            all_data.append(base_data)
            
        time.sleep(0.5) # Jeda 0.5 detik

    # Simpan ke CSV
    if all_data:
        final_df = pd.DataFrame(all_data)
        cols = ['SINTA_ID', 'Nama_PT', 'Cluster', 'Profile_Link'] + [c for c in final_df.columns if c not in ['SINTA_ID', 'Nama_PT', 'Cluster', 'Profile_Link']]
        final_df = final_df[cols]
        final_df.to_csv("data_sinta_final_filtered.csv", index=False)
        print(f"\nSelesai! Data lengkap disimpan di 'data_sinta_final.csv'.")
    else:
        print("\nTidak ada data yang berhasil di-scrape. Periksa koneksi internet Anda.")