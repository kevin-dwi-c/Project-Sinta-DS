import streamlit as st
import pandas as pd
import joblib
import numpy as np

# --- 1. Konfigurasi Halaman ---
st.set_page_config(
    page_title="Dashboard Prediksi Klaster SINTA",
    page_icon="🎓",
    layout="wide"
)

# --- 2. Fungsi untuk Memuat Aset (Model & Data) ---
@st.cache_resource
def load_assets():
    """
    Memuat model, scaler, dan daftar fitur dari file single .pkl
    """
    model_file = 'sinta_model_v1.pkl'
    
    try:
        # Load dictionary dari file
        data = joblib.load(model_file)
        model = data['model']
        scaler = data['scaler']
        features = data['features']
    except FileNotFoundError:
        return None, None, None, None
        
    # Coba load data dummy/awal UPN (Opsional)
    try:
        # Anda bisa mengganti ini dengan file CSV real kampus Anda jika ada
        upnvyk_data = pd.read_csv("upnvyk_current_data.csv")
    except FileNotFoundError:
        # Fallback: Gunakan Nilai UPN dari Gambar sebagai default (PATOKAN AWAL)
        specific_defaults = {
            'Sinta_Score_Overall': 238721.0,
            'Sinta_Score_3Yr': 87652.0,
            'Departments': 35.0,
            'Authors': 611.0,
            'AI2': 126.0,
            'AI4': 71.0,
            'AI8': 495.0,
            'P3': 390.0,
            'P4': 150.0,
            'P7': 303929.0
        }
        
        dummy_data = {}
        for feat in features:
            if feat in specific_defaults:
                dummy_data[feat] = specific_defaults[feat]
            elif 'Score' in feat or 'Sinta' in feat:
                dummy_data[feat] = 500.0  
            elif 'Ratio' in feat:
                dummy_data[feat] = 1.0    
            else:
                dummy_data[feat] = 10.0   
        
        upnvyk_data = pd.DataFrame([dummy_data])
        # Pastikan urutan kolom sesuai dengan features
        upnvyk_data = upnvyk_data[features]
        
        upnvyk_data['Nama_PT'] = "UPN Veteran Yogyakarta (Data Awal)"
        upnvyk_data['Cluster'] = "Belum Mandiri"
        
    return model, scaler, features, upnvyk_data

# Load assets
model, scaler, features, upnvyk_data = load_assets()

# --- 3. Fungsi Helper ---
def get_safe_float(value):
    """Mengonversi nilai menjadi float dengan aman."""
    if pd.isna(value):
        return 0.0
    try:
        return float(value)
    except (ValueError, TypeError):
        return 0.0

# --- 4. Tampilan Utama (Header) ---
st.title("🎓 Dashboard Analisis Klaster SINTA")
st.markdown("""
Aplikasi ini menggunakan **Machine Learning (Random Forest)** untuk memprediksi potensi sebuah kampus 
masuk ke **Klaster Mandiri** berdasarkan indikator kinerja SINTA.
""")
st.info("""
**Catatan Probabilitas:**
Jika probabilitas tidak mencapai 100% meskipun nilai dimaksimalkan, itu **normal**. 
Model Random Forest bekerja dengan "voting" dari ratusan pohon keputusan. Angka >90% sudah menunjukkan kepastian yang sangat mutlak secara statistik.
""")
st.divider()

if model is None:
    st.error(
        f"⚠️ File 'sinta_model_v1.pkl' tidak ditemukan. \n"
        "Silakan jalankan script training (kode Python sebelumnya) terlebih dahulu untuk menghasilkan model."
    )
else:
    # --- 5. Sidebar: Panel Simulasi ---
    st.sidebar.header("🔧 Panel Simulasi 'What-If'")
    st.sidebar.info("Gunakan panel ini untuk mensimulasikan kenaikan kinerja.")

    # Ambil data baris pertama sebagai default value
    current_data = upnvyk_data.iloc[0].fillna(0)
    
    # Tampilkan info kampus saat ini di sidebar
    st.sidebar.markdown(f"**Kampus:** {current_data.get('Nama_PT', 'Simulasi')}")
    st.sidebar.caption(f"Status Awal: {current_data.get('Cluster', '-')}")
    
    input_data = {}

    # --- PENGELOMPOKAN FITUR BERDASARKAN KODE SINTA ---
    # Sesuai struktur SINTA: Score -> Publikasi (Article) -> Kekayaan Intelektual (KI) -> Produktivitas (P)
    
    # 1. Profil Utama & Skor
    main_feats = [f for f in features if 'Score' in f or 'Sinta' in f or 'Author' in f or 'Department' in f]
    
    # 2. Publikasi Internasional & Artikel (Kode AI, AN)
    # AI = Article International?, AN = Article National?
    article_feats = [f for f in features if (f.startswith('AI') or f.startswith('AN')) and f not in main_feats]
    
    # 3. Kekayaan Intelektual (Kode KI)
    hki_feats = [f for f in features if f.startswith('KI')]
    
    # 4. Produktivitas & Pendanaan (Kode P)
    prod_feats = [f for f in features if f.startswith('P') and f not in main_feats and not f.startswith('Pro')] # Avoid 'Profile' column if any
    
    # 5. Sisanya (Dosen/Staff/Lainnya)
    processed_feats = set(main_feats + article_feats + hki_feats + prod_feats)
    other_feats = [f for f in features if f not in processed_feats]

    # Batas Maksimum Global (10 Miliar untuk cover kasus ekstrem)
    GLOBAL_MAX_LIMIT = 10_000_000_000.0

    def render_input(feature_list, label_suffix=""):
        for feature in feature_list:
            current_val = get_safe_float(current_data.get(feature))
            
            # Labeling bantuan
            help_text = f"Nilai saat ini: {current_val:,.0f}"
            
            # Deteksi fitur bernilai besar (Score, Dana, Jumlah besar)
            is_large = current_val > 100 or 'Score' in feature or feature.startswith('P') or 'Author' in feature
            
            if is_large:
                input_data[feature] = st.sidebar.number_input(
                    f"{feature} {label_suffix}",
                    min_value=0.0,
                    max_value=GLOBAL_MAX_LIMIT,
                    value=current_val,
                    step=100.0,
                    help=help_text
                )
            else:
                # Slider untuk rasio atau angka kecil
                max_v = max(10.0, float(current_val * 3))
                input_data[feature] = st.sidebar.slider(
                    f"{feature} {label_suffix}",
                    min_value=0.0,
                    max_value=max_v,
                    value=current_val,
                    step=0.1 if current_val < 10 else 1.0,
                    help=help_text
                )

    # --- RENDER SIDEBAR ---
    
    with st.sidebar.expander("📊 1. Profil Utama & Skor Sinta", expanded=True):
        render_input(main_feats)

    with st.sidebar.expander("🌎 2. Publikasi Artikel (Kode AI/AN)", expanded=False):
        st.caption("AI: Article International, AN: Article National/Non-Accredited")
        render_input(article_feats)

    with st.sidebar.expander("💰 3. Produktivitas & Pendanaan (Kode P)", expanded=False):
        st.caption("Indikator P biasanya terkait jumlah hibah, pendapatan, atau pengabdian.")
        render_input(prod_feats)

    with st.sidebar.expander("💡 4. Kekayaan Intelektual (Kode KI)", expanded=False):
        st.caption("KI: Hak Cipta, Paten, Desain Industri.")
        render_input(hki_feats)
        
    if other_feats:
        with st.sidebar.expander("👥 5. Indikator Lainnya (Dosen/Staff)", expanded=False):
            render_input(other_feats)

    # --- 6. Logika Prediksi ---
    
    # 1. Bungkus input user ke DataFrame (urutan kolom harus sesuai training!)
    input_df = pd.DataFrame([input_data])[features]
    
    # 2. Scaling data input (WAJIB SAMA DENGAN TRAINING)
    input_data_scaled = scaler.transform(input_df)
    
    # 3. Prediksi
    probabilitas = model.predict_proba(input_data_scaled)
    prob_mandiri = probabilitas[0][1] # Ambil probabilitas kelas '1' (Mandiri)
    prediksi_label = "MANDIRI" if prob_mandiri >= 0.5 else "NON-MANDIRI"

    # --- 7. Tampilan Hasil (Main Area) ---
    
    # Kolom Layout
    col1, col2 = st.columns([1, 2])

    with col1:
        st.subheader("Hasil Prediksi")
        
        # Indikator Gauge sederhana menggunakan metric
        st.metric(
            label="Probabilitas Menjadi Mandiri",
            value=f"{prob_mandiri:.2%}",
            delta=f"{prob_mandiri - 0.5:.2%} dari ambang batas",
            delta_color="normal" if prob_mandiri >= 0.5 else "inverse"
        )
        
        if prediksi_label == "MANDIRI":
            st.success("🎉 **PREDIKSI: KLASTER MANDIRI**")
            st.balloons()
        else:
            st.warning("⚠️ **PREDIKSI: BELUM MANDIRI**")
            st.write("Tingkatkan metrik pada sidebar untuk melihat perubahan.")

    with col2:
        st.subheader("🔍 Analisis Faktor Penentu")
        st.write("Fitur mana yang paling mendorong skor naik?")
        
        # Menampilkan Feature Importance
        try:
            # Ambil feature importance dari model
            importance = model.feature_importances_
            
            # Buat DataFrame untuk chart
            fi_df = pd.DataFrame({
                'Fitur': features,
                'Kepentingan (%)': importance * 100
            }).sort_values(by='Kepentingan (%)', ascending=False).head(10) # Top 10
            
            # Tampilkan Bar Chart
            st.bar_chart(fi_df.set_index('Fitur'), color="#FF4B4B")
            
        except Exception as e:
            st.info("Model tidak memiliki atribut feature importance (mungkin bukan Tree-based).")

    # --- 8. Tabel Perbandingan Data ---
    st.divider()
    with st.expander("📊 Lihat Detail Perbandingan Data (Kondisi Awal vs Simulasi)", expanded=True):
        
        # Data Original (Saat Ini)
        df_display_current = pd.DataFrame([input_data]).copy() # Gunakan struktur input
        for f in features:
            df_display_current[f] = get_safe_float(current_data.get(f))
        df_display_current.index = ["Kondisi Awal"]
        
        # Data Simulasi
        df_display_sim = pd.DataFrame([input_data])
        df_display_sim.index = ["Simulasi Anda"]
        
        # Gabung
        df_compare = pd.concat([df_display_current, df_display_sim])
        
        # Tampilkan, transpose agar enak dilihat jika kolom banyak
        st.dataframe(df_compare.T.style.format("{:,.2f}").highlight_max(axis=1, color='lightgreen'))

    st.caption("Developed with Streamlit & Scikit-Learn")