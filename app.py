from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent
EVALUATION_FILE = "evaluasi_metode_clustering.csv"
RESULTS_FILE = "hasil_clustering_sales_transaction.csv"
SALES_FILE = "Sales transaction.csv"
WEEK_COLUMNS = [f"W{i}" for i in range(52)]
REQUIRED_EVALUATION_COLUMNS = {
    "Metode",
    "Silhouette",
    "Jumlah_Cluster",
    "Noise",
    "Proporsi_Noise",
    "Waktu (detik)",
}
COLORS = [
    "#5570F1",
    "#17A98B",
    "#F0A44B",
    "#DA5B75",
    "#9166D8",
    "#41A6C7",
    "#8B9A45",
    "#718096",
]

st.set_page_config(
    page_title="Sales Clustering | Insight Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');

    :root {
        --ink: #17233c;
        --muted: #718096;
        --blue: #5570f1;
        --mint: #17a98b;
        --surface: #ffffff;
    }
    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
        color: var(--ink);
    }
    h1, h2, h3 {
        font-family: 'Manrope', sans-serif;
        letter-spacing: -0.035em;
    }
    .stApp {
        background:
            radial-gradient(ellipse at 12% 0%, rgba(85,112,241,.09), transparent 34%),
            radial-gradient(ellipse at 95% 10%, rgba(23,169,139,.08), transparent 30%),
            #f5f7fb;
    }
    div[data-testid="stSidebar"] {
        background: #17233c;
    }
    div[data-testid="stSidebar"] * {
        color: #eef2ff;
    }
    div[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
        color: #cbd4e9;
    }
    .hero {
        position: relative;
        overflow: hidden;
        padding: 2rem 2.2rem;
        border-radius: 22px;
        margin: .2rem 0 1.5rem 0;
        color: white;
        background: linear-gradient(118deg, #17233c 0%, #263d70 60%, #5570f1 125%);
        box-shadow: 0 18px 45px rgba(30, 48, 91, .16);
    }
    .hero:after {
        content: "";
        position: absolute;
        width: 250px;
        height: 250px;
        right: -40px;
        top: -105px;
        border: 1px solid rgba(255,255,255,.16);
        border-radius: 50%;
        box-shadow: 0 0 0 25px rgba(255,255,255,.035), 0 0 0 55px rgba(255,255,255,.025);
    }
    .hero-kicker {
        color: #b7c5ff;
        font-size: .75rem;
        font-weight: 700;
        letter-spacing: .16em;
        text-transform: uppercase;
        margin-bottom: .45rem;
    }
    .hero h1 {
        color: #fff;
        font-size: clamp(1.7rem, 3vw, 2.45rem);
        line-height: 1.15;
        margin: 0 0 .65rem 0;
    }
    .hero p {
        color: #d3dcf2;
        margin: 0;
        max-width: 760px;
        font-size: .98rem;
    }
    .metric-card {
        height: 100%;
        min-height: 126px;
        padding: 1.15rem 1.25rem;
        background: rgba(255,255,255,.92);
        border: 1px solid #e8edf5;
        border-top: 3px solid var(--accent, #5570f1);
        border-radius: 16px;
        box-shadow: 0 8px 24px rgba(30, 48, 91, .045);
    }
    .metric-label {
        color: #7b879c;
        font-size: .76rem;
        font-weight: 700;
        letter-spacing: .09em;
        text-transform: uppercase;
    }
    .metric-value {
        color: #17233c;
        font-family: 'Manrope', sans-serif;
        font-size: 1.65rem;
        font-weight: 800;
        line-height: 1.25;
        margin: .4rem 0 .2rem;
    }
    .metric-note {
        color: #8994a8;
        font-size: .8rem;
    }
    .section-eyebrow {
        color: #5570f1;
        font-size: .73rem;
        font-weight: 700;
        letter-spacing: .12em;
        text-transform: uppercase;
        margin: .6rem 0 .2rem;
    }
    .insight {
        padding: 1rem 1.15rem;
        border: 1px solid #e4eafb;
        border-left: 4px solid #5570f1;
        border-radius: 12px;
        background: #fff;
        color: #46536b;
        line-height: 1.6;
        margin: .35rem 0 .8rem;
    }
    .insight strong { color: #17233c; }
    .small-note {
        color: #7b879c;
        font-size: .82rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def load_outputs(folder: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    directory = Path(folder)
    evaluation = pd.read_csv(directory / EVALUATION_FILE)
    assignments = pd.read_csv(directory / RESULTS_FILE)

    missing_evaluation = REQUIRED_EVALUATION_COLUMNS.difference(evaluation.columns)
    if missing_evaluation:
        raise ValueError(
            f"Kolom evaluasi tidak lengkap: {', '.join(sorted(missing_evaluation))}"
        )
    if "Product_Code" not in assignments.columns:
        raise ValueError(f"Kolom Product_Code tidak ditemukan di {RESULTS_FILE}.")
    if evaluation["Metode"].duplicated().any():
        raise ValueError("Kolom Metode di file evaluasi harus unik.")
    if assignments["Product_Code"].duplicated().any():
        raise ValueError("Product_Code di file hasil clustering harus unik.")

    numeric_columns = [
        "Silhouette",
        "Jumlah_Cluster",
        "Noise",
        "Proporsi_Noise",
        "Waktu (detik)",
    ]
    for column in numeric_columns:
        evaluation[column] = pd.to_numeric(evaluation[column], errors="coerce")
    return evaluation, assignments


@st.cache_data(show_spinner=False)
def load_sales_summary(file_path: str) -> pd.DataFrame:
    sales = pd.read_csv(file_path)
    required = {"Product_Code", *WEEK_COLUMNS}
    missing = required.difference(sales.columns)
    if missing:
        raise ValueError(
            f"Kolom data penjualan tidak lengkap: {', '.join(sorted(missing))}"
        )

    sales = sales[["Product_Code", *WEEK_COLUMNS]].copy()
    sales[WEEK_COLUMNS] = sales[WEEK_COLUMNS].apply(
        pd.to_numeric, errors="coerce"
    ).fillna(0)
    product_sales = sales.groupby("Product_Code", as_index=False)[WEEK_COLUMNS].mean()
    product_sales["Rata_Rata_Sales"] = product_sales[WEEK_COLUMNS].mean(axis=1)
    product_sales["Total_Sales"] = product_sales[WEEK_COLUMNS].sum(axis=1)
    return product_sales


def metric_card(label: str, value: str, note: str, accent: str) -> None:
    st.markdown(
        f"""
        <div class="metric-card" style="--accent:{accent}">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def cluster_name(value: object) -> str:
    if pd.isna(value):
        return "Tidak tersedia"
    number = int(value)
    return "Noise (-1)" if number == -1 else f"Cluster {number}"


def cluster_sort_key(value: object) -> int:
    return int(value)


def format_method(method: str) -> str:
    return method.replace("-", " · ")


def style_figure(fig: go.Figure, height: int = 390) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=12, r=18, t=35, b=14),
        font=dict(family="DM Sans, sans-serif", color="#43516a"),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        hoverlabel=dict(bgcolor="#17233c", font_color="white"),
    )
    fig.update_xaxes(showgrid=True, gridcolor="#edf1f7", zeroline=False)
    fig.update_yaxes(showgrid=False, zeroline=False)
    return fig


try:
    evaluation_data, assignment_data = load_outputs(str(BASE_DIR))
except (FileNotFoundError, pd.errors.ParserError, pd.errors.EmptyDataError, ValueError) as error:
    st.error(f"Tidak dapat membaca file hasil clustering: {error}")
    st.info(
        f"Pastikan `{EVALUATION_FILE}` dan `{RESULTS_FILE}` berada di folder yang sama "
        "dengan app.py."
    )
    st.stop()

available_methods = [
    method
    for method in evaluation_data["Metode"].astype(str)
    if method in assignment_data.columns
]
if not available_methods:
    st.error("Tidak ada nama metode yang cocok antara kedua file hasil.")
    st.stop()

if len(available_methods) != len(evaluation_data):
    st.warning(
        "Sebagian metode pada file evaluasi tidak memiliki kolom label yang cocok "
        "di file hasil; metode tersebut tidak ditampilkan."
    )

evaluation = evaluation_data[evaluation_data["Metode"].isin(available_methods)].copy()
evaluation = evaluation.sort_values("Silhouette", ascending=False, na_position="last")
best_candidates = evaluation.dropna(subset=["Silhouette"])
best_method = (
    str(best_candidates.iloc[0]["Metode"])
    if not best_candidates.empty
    else available_methods[0]
)

sales_summary = None
sales_path = BASE_DIR / SALES_FILE
sales_warning = None
if sales_path.exists():
    try:
        sales_summary = load_sales_summary(str(sales_path))
    except (pd.errors.ParserError, pd.errors.EmptyDataError, ValueError) as error:
        sales_warning = f"Data mentah tidak dapat dipakai untuk profil penjualan: {error}"
else:
    sales_warning = (
        f"`{SALES_FILE}` tidak ditemukan. Ringkasan evaluasi dan label cluster "
        "tetap tersedia; grafik tren mingguan dan statistik penjualan disembunyikan."
    )

with st.sidebar:
    st.markdown("## 📊 Sales Clustering")
    st.markdown("Dashboard hasil analisis DTW dan FastDTW")
    st.markdown("---")
    selected_method = st.selectbox(
        "Metode untuk eksplorasi",
        options=available_methods,
        index=available_methods.index(best_method),
        format_func=format_method,
    )
    st.markdown("---")
    st.markdown("**Sumber hasil**")
    st.caption(EVALUATION_FILE)
    st.caption(RESULTS_FILE)
    if sales_summary is not None:
        st.caption(SALES_FILE)
    st.markdown("---")
    st.caption("Dashboard ini hanya membaca hasil tersimpan. Tidak ada model yang dijalankan.")

selected_row = evaluation.loc[evaluation["Metode"] == selected_method].iloc[0]
assignments = assignment_data[["Product_Code", selected_method]].copy()
assignments["Cluster"] = pd.to_numeric(assignments[selected_method], errors="coerce")
if sales_summary is not None:
    product_data = assignments.merge(sales_summary, on="Product_Code", how="left")
else:
    product_data = assignments.copy()
product_data["Label_Cluster"] = product_data["Cluster"].map(cluster_name)

best_silhouette = (
    float(best_candidates.iloc[0]["Silhouette"]) if not best_candidates.empty else np.nan
)
product_count = int(assignment_data["Product_Code"].nunique())
number_of_methods = len(available_methods)

st.markdown(
    """
    <div class="hero">
        <div class="hero-kicker">Exploratory analytics · 52 weekly periods</div>
        <h1>Sales Pattern Clustering</h1>
        <p>Jelajahi hasil pengelompokan produk berdasarkan pola penjualan mingguan.
        Semua metrik dan label cluster dimuat dari output CSV yang sudah tersimpan—
        dashboard tidak melatih atau menjalankan ulang model.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if sales_warning:
    st.warning(sales_warning)

overview_tab, compare_tab, cluster_tab, products_tab, methodology_tab = st.tabs(
    [
        "Ringkasan",
        "Perbandingan Metode",
        "Profil Cluster",
        "Eksplorasi Produk",
        "Metode & Pembahasan",
    ]
)

with overview_tab:
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        metric_card(
            "Produk dianalisis",
            f"{product_count:,}",
            "label produk tersimpan",
            "#5570f1",
        )
    with col2:
        metric_card(
            "Metode tersedia",
            str(number_of_methods),
            "memiliki skor dan label cluster",
            "#17a98b",
        )
    with col3:
        metric_card(
            "Skor silhouette terbaik",
            f"{best_silhouette:.3f}" if pd.notna(best_silhouette) else "N/A",
            format_method(best_method),
            "#f0a44b",
        )
    with col4:
        metric_card(
            "Metode terpilih",
            f"{int(selected_row['Jumlah_Cluster'])}",
            f"cluster · {format_method(selected_method)}",
            "#da5b75",
        )

    st.markdown('<div class="section-eyebrow">Gambaran hasil</div>', unsafe_allow_html=True)
    st.subheader("Apa yang paling menonjol?")
    if pd.notna(best_silhouette):
        st.markdown(
            f"""
            <div class="insight">
                <strong>{format_method(best_method)}</strong> memperoleh silhouette
                tertinggi pada output tersimpan, yaitu <strong>{best_silhouette:.3f}</strong>.
                Ini adalah hasil terbaik secara relatif di antara metode yang diuji, tetapi
                nilainya masih menunjukkan pemisahan cluster yang terbatas—interpretasikan
                sebagai segmentasi awal, bukan batas kategori yang mutlak.
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.info("Tidak ada nilai silhouette valid pada file evaluasi.")

    left, right = st.columns([1.2, 1])
    with left:
        st.markdown("#### Kualitas pemisahan")
        score_data = evaluation.dropna(subset=["Silhouette"]).sort_values("Silhouette")
        score_fig = px.bar(
            score_data,
            x="Silhouette",
            y="Metode",
            orientation="h",
            color="Silhouette",
            color_continuous_scale=["#d9e1ff", "#5570f1"],
            labels={"Silhouette": "Silhouette score", "Metode": ""},
            hover_data={"Silhouette": ":.4f"},
        )
        score_fig.add_vline(x=0, line_color="#8994a8", line_dash="dot")
        score_fig.update_coloraxes(showscale=False)
        st.plotly_chart(style_figure(score_fig, 370), use_container_width=True)
    with right:
        st.markdown("#### Waktu clustering")
        runtime_data = evaluation.dropna(subset=["Waktu (detik)"]).sort_values(
            "Waktu (detik)", ascending=True
        )
        runtime_fig = px.bar(
            runtime_data,
            x="Waktu (detik)",
            y="Metode",
            orientation="h",
            color_discrete_sequence=["#17a98b"],
            labels={"Waktu (detik)": "Detik", "Metode": ""},
            hover_data={"Waktu (detik)": ":.4f"},
        )
        runtime_fig.update_xaxes(type="log", title="Detik (skala log)")
        st.plotly_chart(style_figure(runtime_fig, 370), use_container_width=True)

    if sales_summary is not None:
        st.markdown("#### Ringkasan penjualan mingguan")
        overall_weekly = sales_summary[WEEK_COLUMNS].mean(axis=0)
        trend_fig = px.line(
            x=list(range(52)),
            y=overall_weekly.values,
            markers=True,
            labels={"x": "Minggu", "y": "Rata-rata penjualan per produk"},
        )
        trend_fig.update_traces(
            line=dict(color="#5570f1", width=3),
            marker=dict(size=5, color="#17a98b"),
            hovertemplate="Minggu W%{x}<br>Rata-rata: %{y:.2f}<extra></extra>",
        )
        st.plotly_chart(style_figure(trend_fig, 300), use_container_width=True)
        st.caption(
            "Garis ini adalah ringkasan deskriptif dari Sales transaction.csv, "
            "bukan hasil prediksi atau proses training."
        )

with compare_tab:
    st.markdown('<div class="section-eyebrow">Benchmark tersimpan</div>', unsafe_allow_html=True)
    st.subheader("Perbandingan kualitas dan kecepatan")
    st.write(
        "Silhouette mengukur seberapa rapat produk di dalam cluster dibanding jaraknya "
        "ke cluster lain. Semakin tinggi umumnya semakin baik, tetapi nilai antar-metode "
        "perlu dibaca bersama metrik jarak yang dipakai."
    )

    score_col, runtime_col = st.columns(2)
    with score_col:
        st.markdown("#### Silhouette score")
        st.plotly_chart(
            style_figure(
                px.bar(
                    evaluation.dropna(subset=["Silhouette"]).sort_values("Silhouette"),
                    x="Silhouette",
                    y="Metode",
                    orientation="h",
                    color="Silhouette",
                    color_continuous_scale=["#d9e1ff", "#5570f1"],
                    labels={"Silhouette": "Score", "Metode": ""},
                    hover_data={"Silhouette": ":.4f"},
                ).update_coloraxes(showscale=False),
                430,
            ),
            use_container_width=True,
        )
    with runtime_col:
        st.markdown("#### Durasi yang tersimpan")
        runtime_fig = px.bar(
            evaluation.dropna(subset=["Waktu (detik)"]).sort_values("Waktu (detik)"),
            x="Waktu (detik)",
            y="Metode",
            orientation="h",
            color_discrete_sequence=["#17a98b"],
            labels={"Waktu (detik)": "Detik · skala log", "Metode": ""},
            hover_data={"Waktu (detik)": ":.4f"},
        )
        runtime_fig.update_xaxes(type="log")
        st.plotly_chart(style_figure(runtime_fig, 430), use_container_width=True)

    st.markdown("#### Tabel evaluasi")
    display_evaluation = evaluation[
        [
            "Metode",
            "Silhouette",
            "Jumlah_Cluster",
            "Noise",
            "Proporsi_Noise",
            "Waktu (detik)",
        ]
    ].rename(
        columns={
            "Metode": "Metode",
            "Silhouette": "Silhouette",
            "Jumlah_Cluster": "Jumlah cluster",
            "Noise": "Produk noise",
            "Proporsi_Noise": "Proporsi noise",
            "Waktu (detik)": "Waktu (detik)",
        }
    )
    st.dataframe(
        display_evaluation.style.format(
            {
                "Silhouette": "{:.4f}",
                "Proporsi noise": "{:.1%}",
                "Waktu (detik)": "{:.4f}",
            },
            na_rep="—",
        ),
        use_container_width=True,
        hide_index=True,
    )

    st.markdown(
        """
        <div class="insight">
            <strong>Catatan membaca waktu:</strong> kolom waktu pada CSV mencatat tahap
            clustering. Pembuatan matriks jarak DTW/FastDTW dilakukan di tahap notebook
            yang terpisah, sehingga tidak tercakup dalam waktu metode pada tabel ini.
            Perbandingan ini bukan total waktu end-to-end.
        </div>
        <div class="insight">
            <strong>Catatan DBSCAN:</strong> produk noise diberi label <code>-1</code>.
            Silhouette DBSCAN harus ditafsirkan hati-hati karena noise dapat memengaruhi
            penghitungan skor dan bukan cluster bisnis biasa.
        </div>
        """,
        unsafe_allow_html=True,
    )

with cluster_tab:
    st.markdown('<div class="section-eyebrow">Fokus metode terpilih</div>', unsafe_allow_html=True)
    st.subheader(format_method(selected_method))
    if pd.notna(selected_row["Silhouette"]):
        st.caption(
            f"Silhouette {selected_row['Silhouette']:.4f} · "
            f"{int(selected_row['Jumlah_Cluster'])} cluster · "
            f"{int(selected_row['Noise'])} noise · "
            f"{selected_row['Waktu (detik)']:.4f} detik pada tahap clustering."
        )

    distribution = (
        product_data["Label_Cluster"]
        .value_counts()
        .rename_axis("Cluster")
        .reset_index(name="Jumlah produk")
    )
    dist_col, summary_col = st.columns([.85, 1.15])
    with dist_col:
        st.markdown("#### Sebaran anggota")
        distribution_fig = px.pie(
            distribution,
            names="Cluster",
            values="Jumlah produk",
            hole=.58,
            color_discrete_sequence=COLORS,
        )
        distribution_fig.update_traces(
            textposition="inside",
            textinfo="percent+label",
            hovertemplate="%{label}<br>%{value} produk (%{percent})<extra></extra>",
        )
        st.plotly_chart(style_figure(distribution_fig, 350), use_container_width=True)
    with summary_col:
        st.markdown("#### Karakteristik kelompok")
        if "Rata_Rata_Sales" in product_data.columns:
            cluster_summary = (
                product_data.groupby("Label_Cluster", as_index=False)
                .agg(
                    Jumlah_Produk=("Product_Code", "count"),
                    Rata_Rata_Mingguan=("Rata_Rata_Sales", "mean"),
                    Median_Mingguan=("Rata_Rata_Sales", "median"),
                    Rata_Rata_Total=("Total_Sales", "mean"),
                )
                .rename(
                    columns={
                        "Label_Cluster": "Cluster",
                        "Jumlah_Produk": "Jumlah produk",
                        "Rata_Rata_Mingguan": "Rata-rata/minggu",
                        "Median_Mingguan": "Median/minggu",
                        "Rata_Rata_Total": "Rata-rata total 52 minggu",
                    }
                )
            )
            st.dataframe(
                cluster_summary.style.format(
                    {
                        "Rata-rata/minggu": "{:.2f}",
                        "Median/minggu": "{:.2f}",
                        "Rata-rata total 52 minggu": "{:.1f}",
                    }
                ),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("Tambahkan Sales transaction.csv untuk melihat statistik penjualan.")

    if sales_summary is not None:
        st.markdown("#### Pola rata-rata per minggu")
        profile_mode = st.selectbox(
            "Skala grafik",
            [
                "Standarisasi per produk · membandingkan bentuk pola",
                "Penjualan asli · membandingkan besar volume",
            ],
        )
        raw_matrix = product_data[WEEK_COLUMNS].to_numpy(dtype=float)
        if profile_mode.startswith("Standarisasi"):
            row_mean = raw_matrix.mean(axis=1, keepdims=True)
            row_std = raw_matrix.std(axis=1, keepdims=True)
            row_std[row_std == 0] = 1
            profile_matrix = (raw_matrix - row_mean) / row_std
            y_title = "Rata-rata nilai terstandarisasi"
        else:
            profile_matrix = raw_matrix
            y_title = "Rata-rata penjualan"

        profile_fig = go.Figure()
        cluster_values = sorted(
            product_data["Cluster"].dropna().unique(), key=cluster_sort_key
        )
        for index, value in enumerate(cluster_values):
            mask = product_data["Cluster"].to_numpy() == value
            mean_profile = profile_matrix[mask].mean(axis=0)
            profile_fig.add_trace(
                go.Scatter(
                    x=list(range(52)),
                    y=mean_profile,
                    mode="lines",
                    name=cluster_name(value),
                    line=dict(color=COLORS[index % len(COLORS)], width=2.8),
                    hovertemplate="Minggu W%{x}<br>Nilai: %{y:.2f}<extra></extra>",
                )
            )
        profile_fig.update_layout(
            xaxis_title="Minggu",
            yaxis_title=y_title,
            hovermode="x unified",
            legend_title="Kelompok",
        )
        st.plotly_chart(style_figure(profile_fig, 420), use_container_width=True)
        if profile_mode.startswith("Standarisasi"):
            st.caption(
                "Setiap produk distandarisasi untuk grafik ini saja; gunakan tampilan "
                "penjualan asli untuk membandingkan volume antar-cluster. Ini tidak "
                "menjalankan ulang model."
            )

    if "Rata_Rata_Sales" in product_data.columns:
        st.markdown("#### Produk dengan rata-rata penjualan tertinggi")
        top_products = product_data.nlargest(10, "Rata_Rata_Sales")[
            ["Product_Code", "Label_Cluster", "Rata_Rata_Sales", "Total_Sales"]
        ].rename(
            columns={
                "Product_Code": "Kode produk",
                "Label_Cluster": "Cluster",
                "Rata_Rata_Sales": "Rata-rata/minggu",
                "Total_Sales": "Total 52 minggu",
            }
        )
        st.dataframe(
            top_products.style.format(
                {"Rata-rata/minggu": "{:.2f}", "Total 52 minggu": "{:.0f}"}
            ),
            use_container_width=True,
            hide_index=True,
        )

with products_tab:
    st.markdown('<div class="section-eyebrow">Cari dan unduh</div>', unsafe_allow_html=True)
    st.subheader("Eksplorasi anggota cluster")
    filter_col1, filter_col2 = st.columns([1, 1.5])
    with filter_col1:
        cluster_options = sorted(
            product_data["Label_Cluster"].dropna().unique().tolist()
        )
        chosen_clusters = st.multiselect(
            "Tampilkan cluster",
            options=cluster_options,
            default=cluster_options,
        )
    with filter_col2:
        search = st.text_input("Cari kode produk", placeholder="Contoh: P100")

    filtered_products = product_data[
        product_data["Label_Cluster"].isin(chosen_clusters)
    ].copy()
    if search.strip():
        filtered_products = filtered_products[
            filtered_products["Product_Code"]
            .astype(str)
            .str.contains(search.strip(), case=False, na=False)
        ]

    preferred_columns = [
        "Product_Code",
        "Label_Cluster",
        "Rata_Rata_Sales",
        "Total_Sales",
    ]
    visible_columns = [
        column for column in preferred_columns if column in filtered_products.columns
    ]
    table = filtered_products[visible_columns].rename(
        columns={
            "Product_Code": "Kode produk",
            "Label_Cluster": "Cluster",
            "Rata_Rata_Sales": "Rata-rata penjualan/minggu",
            "Total_Sales": "Total penjualan 52 minggu",
        }
    )
    st.caption(f"{len(table):,} produk ditemukan untuk {format_method(selected_method)}.")
    if "Rata-rata penjualan/minggu" in table.columns:
        st.dataframe(
            table.sort_values("Rata-rata penjualan/minggu", ascending=False).style.format(
                {
                    "Rata-rata penjualan/minggu": "{:.3f}",
                    "Total penjualan 52 minggu": "{:.0f}",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.dataframe(table, use_container_width=True, hide_index=True)

    csv_bytes = table.to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇️ Unduh hasil filter sebagai CSV",
        data=csv_bytes,
        file_name=f"produk_{selected_method.lower().replace('-', '_')}.csv",
        mime="text/csv",
    )

with methodology_tab:
    st.markdown('<div class="section-eyebrow">Panduan presentasi</div>', unsafe_allow_html=True)
    st.subheader("Metode, interpretasi, dan batasan")
    st.markdown(
        """
        #### Data dan alur analisis
        1. Setiap baris mewakili produk; kolom **W0–W51** mewakili 52 periode penjualan mingguan.
        2. Nilai mingguan digunakan untuk membentuk deret waktu per produk. Jika suatu kode
           produk muncul lebih dari sekali, ringkasan dashboard memakai rata-rata per minggu.
        3. Notebook menstandarisasi setiap deret waktu agar bentuk pola lebih mudah dibandingkan,
           terlepas dari perbedaan skala penjualan.
        4. Dashboard membaca skor evaluasi dari `evaluasi_metode_clustering.csv` dan label
           produk dari `hasil_clustering_sales_transaction.csv`. Perhitungan model tidak diulang.

        #### Algoritma yang dibandingkan
        - **TimeSeriesKMeans-DTW**: K-Means deret waktu dengan jarak DTW.
        - **KMeans-Euclidean**: baseline dengan jarak Euclidean.
        - **KMedoids-DTW / FastDTW**: medoid dipilih berdasarkan matriks jarak terkait.
        - **Agglomerative-DTW / FastDTW**: penggabungan hierarkis dengan average linkage.
        - **DBSCAN-DTW / FastDTW**: pengelompokan berbasis kepadatan; label `-1` berarti noise.

        #### Cara membahas hasil
        - Mulai dari metode dengan silhouette tertinggi, lalu jelaskan jumlah cluster dan
          apakah ada produk noise.
        - Periksa distribusi anggota dan pola mingguannya. Cluster besar tidak otomatis berarti
          cluster paling baik; lihat juga perbedaan pola serta ringkasan penjualannya.
        """
    )
    if pd.notna(best_silhouette):
        st.markdown(
            f"- Silhouette tertinggi pada file saat ini adalah **{format_method(best_method)} "
            f"({best_silhouette:.4f})**. Nilai ini positif tetapi relatif kecil, sehingga "
            "hasil lebih tepat dipresentasikan sebagai segmentasi eksploratif dengan "
            "pemisahan yang masih terbatas."
        )
    st.markdown(
        """

        #### Batasan interpretasi
        - Skor silhouette untuk K-Means Euclidean dihitung dengan jarak Euclidean, sedangkan
          beberapa metode lain memakai matriks DTW/FastDTW. Karena dasar jaraknya berbeda,
          skor bukan perbandingan yang sepenuhnya apple-to-apple.
        - Untuk DBSCAN, noise berlabel `-1` perlu dibedakan dari cluster produk biasa;
          silhouette DBSCAN dapat terpengaruh oleh perlakuan label noise.
        - Waktu yang tersimpan di CSV adalah waktu tahap clustering. Pembuatan matriks jarak
          merupakan tahap terpisah dan tidak termasuk dalam angka runtime yang ditampilkan.
        - FastDTW adalah pendekatan aproksimasi terhadap DTW. Perbedaan hasil bisa dipengaruhi
          oleh aproksimasi jarak maupun perilaku algoritma clustering.
        """
    )

    best_result_summary = (
        f"{format_method(best_method)} ({best_silhouette:.4f})"
        if pd.notna(best_silhouette)
        else "tidak tersedia"
    )
    st.markdown(
        f"""
        <div class="insight">
            <strong>Pesan utama untuk presentasi:</strong> metode dengan silhouette tertinggi pada
            output tersimpan adalah {best_result_summary}. Namun, skor tersebut masih rendah secara absolut,
            pengukuran antar-metode memakai dasar jarak berbeda, dan DBSCAN menghasilkan noise.
            Karena itu, sampaikan sebagai indikasi pola yang ditemukan—bukan segmentasi final
            tanpa validasi bisnis tambahan.
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("---")
st.markdown(
    '<p class="small-note" style="text-align:center;">'
    "Sales Pattern Clustering · Read-only results dashboard · DTW vs FastDTW"
    "</p>",
    unsafe_allow_html=True,
)
