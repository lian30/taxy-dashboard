import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from scipy.stats import ttest_ind, chi2_contingency
import random
from datetime import datetime, timedelta

st.set_page_config(
    page_title="Taxy Dashboard",
    page_icon="🧾",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── CSS ───────────────────────────────────────────────────────
st.markdown("""
<style>
.metric-box {
    background: #f8f9fa;
    border-radius: 10px;
    padding: 15px;
    text-align: center;
    border-left: 4px solid #2196F3;
}
</style>
""", unsafe_allow_html=True)

# ── Generate Data ─────────────────────────────────────────────
@st.cache_data
def load_data():
    np.random.seed(42)
    random.seed(42)
    n = 5000

    profesi_list = ['Karyawan Swasta','Freelancer','UMKM','Content Creator',
                    'PNS/BUMN','Mahasiswa','Wirausaha','Profesional']
    profesi_prob = [0.30,0.18,0.15,0.10,0.12,0.05,0.06,0.04]
    provinsi_list= ['DKI Jakarta','Jawa Barat','Jawa Tengah','Jawa Timur',
                    'Banten','Sumatera Utara','Sulawesi Selatan','Bali',
                    'Kalimantan Timur','Lainnya']
    provinsi_prob= [0.22,0.18,0.12,0.14,0.08,0.07,0.05,0.05,0.04,0.05]

    profesi  = np.random.choice(profesi_list, size=n, p=profesi_prob)
    provinsi = np.random.choice(provinsi_list, size=n, p=provinsi_prob)
    usia     = np.random.randint(18, 56, size=n)

    pendapatan_map = {
        'Karyawan Swasta':(5e6,15e6),'Freelancer':(3e6,20e6),
        'UMKM':(4e6,25e6),'Content Creator':(2e6,50e6),
        'PNS/BUMN':(4.5e6,12e6),'Mahasiswa':(5e5,3e6),
        'Wirausaha':(5e6,40e6),'Profesional':(8e6,30e6)
    }
    pendapatan = np.array([np.random.uniform(*pendapatan_map[p]) for p in profesi])
    punya_npwp = np.where(pendapatan>4.5e6,
        np.random.choice([1,0],size=n,p=[0.72,0.28]),
        np.random.choice([1,0],size=n,p=[0.35,0.65]))
    lapor_spt  = np.where(punya_npwp==1,
        np.random.choice([1,0],size=n,p=[0.68,0.32]),0)
    aktif_taxy = np.random.choice([1,0],size=n,p=[0.45,0.55])
    literasi   = np.clip(np.random.normal(55,18,n),10,100)
    skor_lit   = np.clip(
        np.where(aktif_taxy==1, literasi+np.random.uniform(5,20,n), literasi),10,100)

    df = pd.DataFrame({
        'profesi':profesi,'provinsi':provinsi,'usia':usia,
        'pendapatan_bulanan':pendapatan.round(0),
        'punya_npwp':punya_npwp,'lapor_spt':lapor_spt,
        'aktif_taxy':aktif_taxy,'skor_literasi':skor_lit.round(1)
    })
    df['kategori_usia'] = pd.cut(df['usia'],
        bins=[17,25,30,35,45,55],
        labels=['18-25','26-30','31-35','36-45','46-55'])
    return df, profesi_list, profesi_prob

@st.cache_data
def load_pajak():
    np.random.seed(42)
    sektor_list = ['Industri Pengolahan','Perdagangan','Jasa Keuangan',
                   'Pertambangan','Konstruksi','Transportasi',
                   'Informasi & Komunikasi','Real Estate','Pertanian','Lainnya']
    basis = {'Industri Pengolahan':312.5,'Perdagangan':198.3,'Jasa Keuangan':187.6,
             'Pertambangan':145.2,'Konstruksi':89.4,'Transportasi':67.8,
             'Informasi & Komunikasi':54.3,'Real Estate':43.1,'Pertanian':28.7,'Lainnya':156.4}
    growth = {'Industri Pengolahan':[1.05,0.88,1.12,1.09,1.07,1.06],
              'Perdagangan':[1.07,0.85,1.15,1.11,1.08,1.07],
              'Jasa Keuangan':[1.08,0.92,1.10,1.12,1.09,1.08],
              'Pertambangan':[1.03,0.75,1.20,1.18,1.15,1.10],
              'Konstruksi':[1.06,0.80,1.08,1.10,1.07,1.06],
              'Transportasi':[1.04,0.60,1.05,1.14,1.09,1.07],
              'Informasi & Komunikasi':[1.15,1.20,1.18,1.16,1.14,1.13],
              'Real Estate':[1.05,0.82,1.07,1.09,1.06,1.05],
              'Pertanian':[1.04,0.95,1.06,1.05,1.04,1.04],
              'Lainnya':[1.06,0.88,1.10,1.08,1.07,1.06]}
    rows = []
    for s in sektor_list:
        v = basis[s]
        for i, t in enumerate(range(2019,2025)):
            if i > 0: v = v * growth[s][i]
            rows.append({'tahun':t,'sektor':s,
                         'penerimaan':round(v+np.random.normal(0,v*0.02),2)})
    return pd.DataFrame(rows)

@st.cache_data
def load_ab():
    np.random.seed(42)
    return pd.DataFrame({
        'grup':['control']*1000+['treatment']*1000,
        'lapor_spt':np.concatenate([
            np.random.choice([1,0],1000,p=[0.52,0.48]),
            np.random.choice([1,0],1000,p=[0.67,0.33])]),
        'skor_literasi':np.concatenate([
            np.random.normal(54,15,1000).clip(10,100),
            np.random.normal(68,13,1000).clip(10,100)]).round(1)
    })

df, profesi_list, profesi_prob = load_data()
df_pajak = load_pajak()
df_ab    = load_ab()

# ── SIDEBAR ───────────────────────────────────────────────────
st.sidebar.title("🧾 TAXY Dashboard")
st.sidebar.markdown("**Solusi Pajak Praktis untuk Generasi Digital**")
st.sidebar.divider()

halaman = st.sidebar.radio("📋 Navigasi", [
    "🏠 Overview",
    "📊 Penerimaan Pajak",
    "👥 Profil Pengguna",
    "📚 Literasi & Kepatuhan",
    "🧪 A/B Testing"
])

st.sidebar.divider()
st.sidebar.subheader("🔍 Filter")
profesi_filter = st.sidebar.multiselect(
    "Profesi", profesi_list, default=profesi_list)
usia_range = st.sidebar.slider("Rentang Usia", 18, 55, (18, 55))
aktif_filter = st.sidebar.radio("Status Taxy", ["Semua", "Aktif", "Tidak Aktif"])

# Apply filter
df_f = df[df['profesi'].isin(profesi_filter)]
df_f = df_f[(df_f['usia'] >= usia_range[0]) & (df_f['usia'] <= usia_range[1])]
if aktif_filter == "Aktif":
    df_f = df_f[df_f['aktif_taxy'] == 1]
elif aktif_filter == "Tidak Aktif":
    df_f = df_f[df_f['aktif_taxy'] == 0]

# ── HALAMAN: OVERVIEW ─────────────────────────────────────────
if halaman == "🏠 Overview":
    st.title("🧾 TAXY — Dashboard Analitik Pajak")
    st.markdown("**Solusi Pajak Praktis untuk Generasi Digital** | Data 2022–2024")
    st.divider()

    c1,c2,c3,c4,c5 = st.columns(5)
    c1.metric("Total Pengguna",    f"{len(df_f):,}")
    c2.metric("Punya NPWP",        f"{df_f['punya_npwp'].mean()*100:.1f}%")
    c3.metric("Lapor SPT",         f"{df_f['lapor_spt'].mean()*100:.1f}%")
    c4.metric("Aktif Taxy",        f"{df_f['aktif_taxy'].mean()*100:.1f}%")
    c5.metric("Rata-rata Literasi",f"{df_f['skor_literasi'].mean():.1f}/100")

    st.divider()
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Distribusi Profesi")
        pc = df_f['profesi'].value_counts().reset_index()
        pc.columns = ['profesi','jumlah']
        fig = px.bar(pc, x='jumlah', y='profesi', orientation='h',
                     color='jumlah', color_continuous_scale='Blues',
                     labels={'jumlah':'Jumlah','profesi':'Profesi'})
        fig.update_layout(showlegend=False, coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Kepemilikan NPWP & Pelaporan SPT")
        labels = ['Punya NPWP','Tidak NPWP']
        values = [df_f['punya_npwp'].sum(), (df_f['punya_npwp']==0).sum()]
        fig = px.pie(values=values, names=labels,
                     color_discrete_sequence=['#2196F3','#F44336'],
                     hole=0.4)
        fig.update_traces(textposition='inside', textinfo='percent+label')
        st.plotly_chart(fig, use_container_width=True)

# ── HALAMAN: PENERIMAAN PAJAK ─────────────────────────────────
elif halaman == "📊 Penerimaan Pajak":
    st.title("📊 Analisis Penerimaan Pajak Indonesia 2019–2024")
    st.divider()

    pajak_tahunan = df_pajak.groupby('tahun')['penerimaan'].sum().reset_index()
    pajak_tahunan['growth'] = pajak_tahunan['penerimaan'].pct_change()*100

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Total Penerimaan per Tahun")
        fig = px.bar(pajak_tahunan, x='tahun', y='penerimaan',
                     color=pajak_tahunan['tahun'].apply(lambda x: 'COVID-19' if x==2020 else 'Normal'),
                     color_discrete_map={'COVID-19':'#F44336','Normal':'#2196F3'},
                     labels={'penerimaan':'Penerimaan (Triliun Rp)','tahun':'Tahun'},
                     text=pajak_tahunan['penerimaan'].apply(lambda x: f'Rp{x:.0f}T'))
        fig.update_traces(textposition='outside')
        fig.update_layout(showlegend=True)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Growth Rate (%)")
        gd = pajak_tahunan.dropna()
        fig = px.bar(gd, x='tahun', y='growth',
                     color=gd['growth'].apply(lambda x: 'Positif' if x>=0 else 'Negatif'),
                     color_discrete_map={'Positif':'#4CAF50','Negatif':'#F44336'},
                     labels={'growth':'Growth (%)','tahun':'Tahun'},
                     text=gd['growth'].apply(lambda x: f'{x:.1f}%'))
        fig.update_traces(textposition='outside')
        fig.update_layout(showlegend=True)
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Kontribusi per Sektor (2024)")
    pajak_2024 = df_pajak[df_pajak['tahun']==2024].groupby('sektor')['penerimaan'].sum().reset_index()
    pajak_2024 = pajak_2024.sort_values('penerimaan', ascending=False)

    col1, col2 = st.columns(2)
    with col1:
        fig = px.pie(pajak_2024, values='penerimaan', names='sektor',
                     title='Proporsi per Sektor', hole=0.3)
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        fig = px.bar(pajak_2024.sort_values('penerimaan'),
                     x='penerimaan', y='sektor', orientation='h',
                     color='penerimaan', color_continuous_scale='Viridis',
                     labels={'penerimaan':'Penerimaan (Triliun Rp)','sektor':'Sektor'})
        fig.update_layout(coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)

# ── HALAMAN: PROFIL PENGGUNA ──────────────────────────────────
elif halaman == "👥 Profil Pengguna":
    st.title("👥 Profil Demografis & Kepatuhan Pengguna")
    st.divider()

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("% Lapor SPT per Profesi")
        kp = df_f.groupby('profesi').agg(
            total=('lapor_spt','count'), lapor=('lapor_spt','sum')).reset_index()
        kp['pct'] = kp['lapor']/kp['total']*100
        kp = kp.sort_values('pct')
        fig = px.bar(kp, x='pct', y='profesi', orientation='h',
                     color='pct', color_continuous_scale='RdYlGn',
                     labels={'pct':'% Lapor SPT','profesi':'Profesi'},
                     text=kp['pct'].apply(lambda x: f'{x:.1f}%'))
        fig.update_traces(textposition='outside')
        fig.update_layout(coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("% Lapor SPT per Provinsi")
        kprov = df_f.groupby('provinsi').agg(
            total=('lapor_spt','count'), lapor=('lapor_spt','sum')).reset_index()
        kprov['pct'] = kprov['lapor']/kprov['total']*100
        kprov = kprov.sort_values('pct')
        fig = px.bar(kprov, x='pct', y='provinsi', orientation='h',
                     color='pct', color_continuous_scale='Blues',
                     labels={'pct':'% Lapor SPT','provinsi':'Provinsi'},
                     text=kprov['pct'].apply(lambda x: f'{x:.1f}%'))
        fig.update_traces(textposition='outside')
        fig.update_layout(coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Pendapatan vs Kepatuhan")
    sample = df_f.sample(min(1000, len(df_f)), random_state=42)
    fig = px.scatter(sample, x='pendapatan_bulanan', y='skor_literasi',
                     color=sample['lapor_spt'].map({1:'Lapor SPT',0:'Tidak Lapor'}),
                     color_discrete_map={'Lapor SPT':'#4CAF50','Tidak Lapor':'#F44336'},
                     opacity=0.5, size_max=6,
                     labels={'pendapatan_bulanan':'Pendapatan (Rp)',
                              'skor_literasi':'Skor Literasi'})
    st.plotly_chart(fig, use_container_width=True)

# ── HALAMAN: LITERASI & KEPATUHAN ────────────────────────────
elif halaman == "📚 Literasi & Kepatuhan":
    st.title("📚 Literasi Pajak & Efektivitas Taxy")
    st.divider()

    aktif  = df_f[df_f['aktif_taxy']==1]['skor_literasi']
    tidak  = df_f[df_f['aktif_taxy']==0]['skor_literasi']
    t_stat, p_val = ttest_ind(aktif, tidak)

    col1, col2, col3 = st.columns(3)
    col1.metric("Rata-rata Literasi (Aktif Taxy)",  f"{aktif.mean():.1f}")
    col2.metric("Rata-rata Literasi (Tidak Aktif)", f"{tidak.mean():.1f}")
    col3.metric("Perbedaan Signifikan?",
                "✅ Ya" if p_val < 0.05 else "❌ Tidak",
                f"p = {p_val:.4f}")

    st.divider()
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Distribusi Skor Literasi")
        fig = go.Figure()
        fig.add_trace(go.Histogram(x=tidak, name='Tidak Aktif',
                                    opacity=0.6, marker_color='#9E9E9E', nbinsx=25))
        fig.add_trace(go.Histogram(x=aktif, name='Aktif Taxy',
                                    opacity=0.6, marker_color='#4CAF50', nbinsx=25))
        fig.update_layout(barmode='overlay',
                          xaxis_title='Skor Literasi', yaxis_title='Frekuensi')
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("% Lapor SPT: Aktif vs Tidak Aktif Taxy")
        # Pakai df (dataset penuh) agar selalu ada 2 grup meski filter aktif
        kp_taxy = df.groupby('aktif_taxy')['lapor_spt'].mean().reset_index()
        kp_taxy['label'] = kp_taxy['aktif_taxy'].map({0:'Tidak Aktif', 1:'Aktif Taxy'})
        kp_taxy['pct']   = kp_taxy['lapor_spt'] * 100
        fig = px.bar(kp_taxy, x='label', y='pct',
                     color='label',
                     color_discrete_map={'Tidak Aktif':'#9E9E9E','Aktif Taxy':'#4CAF50'},
                     labels={'label':'Status','pct':'% Lapor SPT'},
                     text=kp_taxy['pct'].apply(lambda v: f'{v:.1f}%'))
        fig.update_traces(textposition='outside')
        fig.update_layout(showlegend=False, yaxis_range=[0,100])
        st.plotly_chart(fig, use_container_width=True)

# ── HALAMAN: A/B TESTING ──────────────────────────────────────
elif halaman == "🧪 A/B Testing":
    st.title("🧪 A/B Testing — Efektivitas Fitur Edukasi Taxy")
    st.divider()

    control   = df_ab[df_ab['grup']=='control']
    treatment = df_ab[df_ab['grup']=='treatment']
    n_c, n_t  = len(control), len(treatment)
    conv_c    = control['lapor_spt'].sum()
    conv_t    = treatment['lapor_spt'].sum()
    rate_c    = conv_c/n_c
    rate_t    = conv_t/n_t
    lift      = (rate_t-rate_c)/rate_c*100
    contingency = np.array([[conv_c,n_c-conv_c],[conv_t,n_t-conv_t]])
    chi2, p_chi2, _, _ = chi2_contingency(contingency)

    st.subheader("Hipotesis")
    st.markdown("""
    - **H₀:** Tidak ada perbedaan tingkat pelaporan SPT antara control dan treatment
    - **H₁:** Treatment (dengan fitur edukasi) memiliki tingkat pelaporan SPT lebih tinggi
    - **α = 0.05**
    """)
    st.divider()

    col1,col2,col3,col4 = st.columns(4)
    col1.metric("Control (Lapor SPT)",   f"{rate_c:.1%}")
    col2.metric("Treatment (Lapor SPT)", f"{rate_t:.1%}", f"+{lift:.1f}% lift")
    col3.metric("Chi-square",            f"{chi2:.4f}")
    col4.metric("p-value",               f"{p_chi2:.4f}",
                "✅ Signifikan" if p_chi2 < 0.05 else "❌ Tidak Signifikan")

    st.divider()
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Conversion Rate dengan 95% CI")
        from statsmodels.stats.proportion import proportion_confint
        ci_c = proportion_confint(conv_c, n_c, alpha=0.05, method='wilson')
        ci_t = proportion_confint(conv_t, n_t, alpha=0.05, method='wilson')
        fig = go.Figure()
        fig.add_trace(go.Bar(name='Control',   x=['Control'],
                              y=[rate_c*100], marker_color='#9E9E9E',
                              error_y=dict(type='data', symmetric=False,
                                           array=[(ci_c[1]-rate_c)*100],
                                           arrayminus=[(rate_c-ci_c[0])*100])))
        fig.add_trace(go.Bar(name='Treatment', x=['Treatment'],
                              y=[rate_t*100], marker_color='#4CAF50',
                              error_y=dict(type='data', symmetric=False,
                                           array=[(ci_t[1]-rate_t)*100],
                                           arrayminus=[(rate_t-ci_t[0])*100])))
        fig.update_layout(yaxis_title='% Lapor SPT', yaxis_range=[0,100],
                          showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Distribusi Skor Literasi")
        fig = go.Figure()
        fig.add_trace(go.Histogram(x=control['skor_literasi'], name='Control',
                                    opacity=0.6, marker_color='#9E9E9E', nbinsx=25))
        fig.add_trace(go.Histogram(x=treatment['skor_literasi'], name='Treatment',
                                    opacity=0.6, marker_color='#4CAF50', nbinsx=25))
        fig.update_layout(barmode='overlay',
                          xaxis_title='Skor Literasi', yaxis_title='Frekuensi')
        st.plotly_chart(fig, use_container_width=True)

    st.divider()
    kesimpulan = "✅ **TOLAK H₀** — Fitur edukasi interaktif Taxy terbukti secara statistik meningkatkan kepatuhan pelaporan SPT." if p_chi2 < 0.05 else "❌ **GAGAL TOLAK H₀** — Tidak ada perbedaan signifikan."
    st.success(kesimpulan) if p_chi2 < 0.05 else st.error(kesimpulan)

# ── FOOTER ────────────────────────────────────────────────────
st.sidebar.divider()
st.sidebar.caption("© 2026 Taxy — Capstone Project\nData Science & Analytics")
