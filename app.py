from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

# -----------------------------
# App config
# -----------------------------
st.set_page_config(
    page_title="Hotel Review Intelligence Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_ROOT / "outputs"

DATA_FILES: Dict[str, Path] = {
    "VADER Output": OUTPUT_DIR / "hotel_reviews_with_sentiment.xlsx",
    "RoBERTa Output": OUTPUT_DIR / "hotel_reviews_roberta_lenient_sentiment.xlsx",
    "BERT Output": OUTPUT_DIR / "hotel_reviews_bert_full_sentiment.xlsx",
    "Sarcasm Output": OUTPUT_DIR / "hotel_reviews_sarcasm.xlsx",
    "Batch Sarcasm Output": OUTPUT_DIR / "hotels_sarcasm_batch_processed.xlsx",
    "Sentiment + Sarcasm Output": OUTPUT_DIR / "hotels_combined_analysis.xlsx",
    "Final Combined Output": OUTPUT_DIR / "hotel_reviews_combined_sentiment_final.xlsx",
}

BASE_COLUMNS = [
    "Hotel name",
    "Reviewer Name",
    "Traveller Type",
    "Date of Review",
    "Review Summary",
]


# -----------------------------
# Helpers
# -----------------------------
@st.cache_data(show_spinner=False)
def read_excel(path: Path) -> pd.DataFrame:
    return pd.read_excel(path)


def safe_load(path: Path) -> Optional[pd.DataFrame]:
    if not path.exists():
        return None
    try:
        return read_excel(path)
    except Exception:
        return None


def sentiment_label_from_binary(value: int) -> str:
    return "Positive" if int(value) == 1 else "Negative"


def add_binary_label(df: pd.DataFrame, binary_col: str, out_col: str) -> pd.DataFrame:
    dfx = df.copy()
    if binary_col in dfx.columns:
        dfx[out_col] = dfx[binary_col].fillna(0).astype(int).map({1: "Positive", 0: "Negative"})
    return dfx


def show_missing_file_message(name: str, path: Path) -> None:
    st.warning(f"{name} not found at: {path}")


def model_distribution_chart(df: pd.DataFrame, col: str, title: str):
    counts = (
        df[col]
        .dropna()
        .astype(str)
        .value_counts()
        .rename_axis("Label")
        .reset_index(name="Count")
    )
    fig = px.bar(
        counts,
        x="Label",
        y="Count",
        text="Count",
        color="Label",
        title=title,
        template="plotly_white",
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(showlegend=False, height=380)
    return fig


def show_header() -> None:
    st.title("🏨 Hotel Review Intelligence Dashboard")
    st.caption(
        "Project-focused dashboard for multi-model sentiment analysis (VADER, RoBERTa, BERT) "
        "and sarcasm detection with final consensus comparison."
    )


# -----------------------------
# Data loading
# -----------------------------
loaded: Dict[str, Optional[pd.DataFrame]] = {k: safe_load(v) for k, v in DATA_FILES.items()}

# Primary datasets
vader_df = loaded["VADER Output"]
roberta_df = loaded["RoBERTa Output"]
bert_df = loaded["BERT Output"]
sarcasm_df = loaded["Sarcasm Output"]
batch_sarcasm_df = loaded["Batch Sarcasm Output"]
combined_sar_sent_df = loaded["Sentiment + Sarcasm Output"]
final_combined_df = loaded["Final Combined Output"]


# -----------------------------
# Sidebar
# -----------------------------
st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Go to",
    [
        "Overview",
        "Model Performance",
        "Sarcasm Insights",
        "Consensus Comparison",
        "Data Explorer",
        "Project Pipeline",
    ],
)

st.sidebar.markdown("---")
st.sidebar.subheader("Dataset Availability")
for name, path in DATA_FILES.items():
    status = "✅" if path.exists() else "❌"
    st.sidebar.write(f"{status} {name}")


# -----------------------------
# Overview page
# -----------------------------
if page == "Overview":
    show_header()

    # Select best available dataset for global KPIs
    kpi_df = final_combined_df
    if kpi_df is None:
        kpi_df = combined_sar_sent_df
    if kpi_df is None:
        kpi_df = bert_df if bert_df is not None else roberta_df

    if kpi_df is None:
        st.error("No output files found. Run notebooks first to generate files in outputs/.")
        st.stop()

    total_reviews = len(kpi_df)

    # Positive rate (prefer consensus, fallback to any known binary column)
    positive_col_candidates = [
        "consensus_sentiment",
        "bert_sentiment",
        "roberta_sentiment",
        "vader_sentiment",
        "sentiment",
    ]
    positive_rate = np.nan
    used_col = None
    for col in positive_col_candidates:
        if col in kpi_df.columns:
            used_col = col
            positive_rate = float(pd.to_numeric(kpi_df[col], errors="coerce").fillna(0).mean() * 100)
            break

    # Sarcasm rate from best available sarcasm dataset
    sarcasm_source = combined_sar_sent_df if combined_sar_sent_df is not None else sarcasm_df
    sarcasm_rate = np.nan
    if sarcasm_source is not None and "sarcasm" in sarcasm_source.columns:
        sarcasm_rate = float(pd.to_numeric(sarcasm_source["sarcasm"], errors="coerce").fillna(0).mean() * 100)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Reviews", f"{total_reviews:,}")
    c2.metric("Positive Rate", "N/A" if np.isnan(positive_rate) else f"{positive_rate:.1f}%")
    c3.metric("Sarcasm Rate", "N/A" if np.isnan(sarcasm_rate) else f"{sarcasm_rate:.1f}%")
    c4.metric("Files Available", f"{sum(p.exists() for p in DATA_FILES.values())}/{len(DATA_FILES)}")

    st.markdown("### Quick Project Summary")
    st.info(
        "This dashboard consolidates outputs from VADER, RoBERTa, BERT, and sarcasm modules. "
        "It helps compare model behavior, inspect consensus sentiment, and explore review-level results."
    )

    if final_combined_df is not None and "consensus_sentiment" in final_combined_df.columns:
        local = add_binary_label(final_combined_df, "consensus_sentiment", "Consensus Label")
        st.plotly_chart(
            model_distribution_chart(local, "Consensus Label", "Consensus Sentiment Distribution"),
            use_container_width=True,
        )
    else:
        st.warning("Final combined file is missing or does not contain consensus columns.")


# -----------------------------
# Model performance page
# -----------------------------
elif page == "Model Performance":
    show_header()
    st.subheader("🔍 Per-Model Sentiment Insights")

    col_left, col_mid, col_right = st.columns(3)

    with col_left:
        st.markdown("#### VADER")
        if vader_df is None:
            show_missing_file_message("VADER Output", DATA_FILES["VADER Output"])
        else:
            tmp = add_binary_label(vader_df, "sentiment", "VADER Label")
            if "VADER Label" in tmp.columns:
                st.plotly_chart(
                    model_distribution_chart(tmp, "VADER Label", "VADER Sentiment"),
                    use_container_width=True,
                )
            if "sentiment_score" in tmp.columns:
                fig = px.histogram(
                    tmp,
                    x="sentiment_score",
                    nbins=40,
                    title="VADER Score Distribution",
                    template="plotly_white",
                )
                fig.update_layout(height=320)
                st.plotly_chart(fig, use_container_width=True)

    with col_mid:
        st.markdown("#### RoBERTa")
        if roberta_df is None:
            show_missing_file_message("RoBERTa Output", DATA_FILES["RoBERTa Output"])
        else:
            if "roberta_label" in roberta_df.columns:
                st.plotly_chart(
                    model_distribution_chart(roberta_df, "roberta_label", "RoBERTa Labels"),
                    use_container_width=True,
                )
            if "roberta_score" in roberta_df.columns:
                fig = px.histogram(
                    roberta_df,
                    x="roberta_score",
                    nbins=40,
                    title="RoBERTa Confidence Distribution",
                    template="plotly_white",
                )
                fig.update_layout(height=320)
                st.plotly_chart(fig, use_container_width=True)

    with col_right:
        st.markdown("#### BERT")
        if bert_df is None:
            show_missing_file_message("BERT Output", DATA_FILES["BERT Output"])
        else:
            if "stars" in bert_df.columns:
                stars_df = bert_df.copy()
                stars_df["stars"] = pd.to_numeric(stars_df["stars"], errors="coerce")
                fig = px.histogram(
                    stars_df,
                    x="stars",
                    nbins=5,
                    title="BERT Star Prediction Distribution",
                    template="plotly_white",
                )
                fig.update_layout(height=380)
                st.plotly_chart(fig, use_container_width=True)
            if "sentiment" in bert_df.columns:
                tmp = add_binary_label(bert_df, "sentiment", "BERT Label")
                st.plotly_chart(
                    model_distribution_chart(tmp, "BERT Label", "BERT Binary Sentiment"),
                    use_container_width=True,
                )

    # Cross-model comparison
    st.markdown("### Cross-Model Positive Rate Comparison")
    comparison = []
    if vader_df is not None and "sentiment" in vader_df.columns:
        comparison.append(("VADER", pd.to_numeric(vader_df["sentiment"], errors="coerce").fillna(0).mean() * 100))
    if roberta_df is not None and "roberta_sentiment" in roberta_df.columns:
        comparison.append(("RoBERTa", pd.to_numeric(roberta_df["roberta_sentiment"], errors="coerce").fillna(0).mean() * 100))
    if bert_df is not None and "sentiment" in bert_df.columns:
        comparison.append(("BERT", pd.to_numeric(bert_df["sentiment"], errors="coerce").fillna(0).mean() * 100))

    if comparison:
        comp_df = pd.DataFrame(comparison, columns=["Model", "Positive %"])
        fig = px.bar(
            comp_df,
            x="Model",
            y="Positive %",
            color="Model",
            text=comp_df["Positive %"].map(lambda x: f"{x:.1f}%"),
            template="plotly_white",
            title="Model-Level Positive Share",
        )
        fig.update_traces(textposition="outside")
        fig.update_layout(showlegend=False, height=420)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("No comparable sentiment columns available.")


# -----------------------------
# Sarcasm page
# -----------------------------
elif page == "Sarcasm Insights":
    show_header()
    st.subheader("🎭 Sarcasm Detection Insights")

    source_name = st.radio(
        "Choose sarcasm dataset",
        ["Standalone sarcasm output", "Batch sarcasm output", "Combined sentiment+sarcasm output"],
        horizontal=True,
    )

    selected = None
    if source_name == "Standalone sarcasm output":
        selected = sarcasm_df
    elif source_name == "Batch sarcasm output":
        selected = batch_sarcasm_df
    else:
        selected = combined_sar_sent_df

    if selected is None:
        st.error("Selected sarcasm dataset not available.")
        st.stop()

    if "sarcasm" in selected.columns:
        s_rate = pd.to_numeric(selected["sarcasm"], errors="coerce").fillna(0).mean() * 100
        st.metric("Sarcasm Rate", f"{s_rate:.2f}%")

        tmp = selected.copy()
        tmp["Sarcasm Label"] = pd.to_numeric(tmp["sarcasm"], errors="coerce").fillna(0).astype(int).map(
            {1: "Sarcastic", 0: "Non-sarcastic"}
        )
        st.plotly_chart(
            model_distribution_chart(tmp, "Sarcasm Label", "Sarcasm Class Distribution"),
            use_container_width=True,
        )

    col1, col2 = st.columns(2)

    with col1:
        if "sarcasm_confidence" in selected.columns:
            fig = px.histogram(
                selected,
                x="sarcasm_confidence",
                nbins=30,
                template="plotly_white",
                title="Sarcasm Confidence Distribution",
            )
            fig.update_layout(height=360)
            st.plotly_chart(fig, use_container_width=True)

    with col2:
        if "sarcasm_reason" in selected.columns:
            top_reasons = (
                selected["sarcasm_reason"]
                .dropna()
                .astype(str)
                .value_counts()
                .head(10)
                .rename_axis("Reason")
                .reset_index(name="Count")
            )
            if not top_reasons.empty:
                fig = px.bar(
                    top_reasons,
                    x="Count",
                    y="Reason",
                    orientation="h",
                    template="plotly_white",
                    title="Top Sarcasm Triggers",
                )
                fig.update_layout(height=360, yaxis={"categoryorder": "total ascending"})
                st.plotly_chart(fig, use_container_width=True)

    display_cols = [c for c in ["Review Summary", "sarcasm", "sarcasm_confidence", "sarcasm_reason", "sarcasm_type"] if c in selected.columns]
    if display_cols:
        st.markdown("### Review-level Sarcasm Samples")
        st.dataframe(selected[display_cols].head(100), use_container_width=True, hide_index=True)


# -----------------------------
# Consensus page
# -----------------------------
elif page == "Consensus Comparison":
    show_header()
    st.subheader("🤝 Multi-Model Consensus")

    if final_combined_df is None:
        show_missing_file_message("Final Combined Output", DATA_FILES["Final Combined Output"])
        st.stop()

    required = ["vader_sentiment", "bert_sentiment", "roberta_sentiment", "consensus_sentiment", "consensus_votes"]
    missing = [c for c in required if c not in final_combined_df.columns]
    if missing:
        st.error(f"Final file missing required columns: {missing}")
        st.stop()

    dfc = final_combined_df.copy()

    # Basic KPIs
    c1, c2, c3 = st.columns(3)
    c1.metric("Total Rows", f"{len(dfc):,}")
    c2.metric("Avg Consensus Votes", f"{pd.to_numeric(dfc['consensus_votes'], errors='coerce').mean():.2f}")
    c3.metric(
        "Consensus Positive %",
        f"{pd.to_numeric(dfc['consensus_sentiment'], errors='coerce').fillna(0).mean() * 100:.1f}%",
    )

    # Agreement profile
    votes_counts = (
        pd.to_numeric(dfc["consensus_votes"], errors="coerce")
        .fillna(0)
        .astype(int)
        .value_counts()
        .sort_index()
        .rename_axis("Votes")
        .reset_index(name="Count")
    )
    fig_votes = px.bar(
        votes_counts,
        x="Votes",
        y="Count",
        color="Votes",
        text="Count",
        title="Consensus Vote Strength Distribution",
        template="plotly_white",
    )
    fig_votes.update_traces(textposition="outside")
    fig_votes.update_layout(showlegend=False, height=400)
    st.plotly_chart(fig_votes, use_container_width=True)

    # Model-by-model positive share
    model_comp = pd.DataFrame(
        {
            "Model": ["VADER", "RoBERTa", "BERT", "Consensus"],
            "Positive %": [
                pd.to_numeric(dfc["vader_sentiment"], errors="coerce").fillna(0).mean() * 100,
                pd.to_numeric(dfc["roberta_sentiment"], errors="coerce").fillna(0).mean() * 100,
                pd.to_numeric(dfc["bert_sentiment"], errors="coerce").fillna(0).mean() * 100,
                pd.to_numeric(dfc["consensus_sentiment"], errors="coerce").fillna(0).mean() * 100,
            ],
        }
    )
    fig_comp = px.bar(
        model_comp,
        x="Model",
        y="Positive %",
        color="Model",
        text=model_comp["Positive %"].map(lambda x: f"{x:.1f}%"),
        template="plotly_white",
        title="Positive Sentiment Share by Model",
    )
    fig_comp.update_layout(showlegend=False, height=420)
    fig_comp.update_traces(textposition="outside")
    st.plotly_chart(fig_comp, use_container_width=True)

    st.markdown("### Combined Output Preview")
    st.dataframe(dfc.head(200), use_container_width=True, hide_index=True)


# -----------------------------
# Data explorer page
# -----------------------------
elif page == "Data Explorer":
    show_header()
    st.subheader("🧪 Interactive Data Explorer")

    selected_name = st.selectbox("Choose dataset", list(DATA_FILES.keys()))
    selected_path = DATA_FILES[selected_name]
    df = safe_load(selected_path)

    if df is None:
        show_missing_file_message(selected_name, selected_path)
        st.stop()

    st.write(f"Rows: {len(df):,} | Columns: {len(df.columns)}")

    with st.expander("Column details", expanded=False):
        meta = pd.DataFrame(
            {
                "column": df.columns,
                "dtype": [str(df[c].dtype) for c in df.columns],
                "missing_values": [int(df[c].isna().sum()) for c in df.columns],
            }
        )
        st.dataframe(meta, use_container_width=True, hide_index=True)

    # Basic filters
    f1, f2 = st.columns(2)
    filtered = df.copy()

    with f1:
        if "Hotel name" in df.columns:
            hotels = sorted([x for x in df["Hotel name"].dropna().astype(str).unique().tolist() if x.strip()])
            chosen_hotels = st.multiselect("Filter by hotel", hotels)
            if chosen_hotels:
                filtered = filtered[filtered["Hotel name"].astype(str).isin(chosen_hotels)]

    with f2:
        if "Traveller Type" in df.columns:
            ttypes = sorted([x for x in df["Traveller Type"].dropna().astype(str).unique().tolist() if x.strip()])
            chosen_types = st.multiselect("Filter by traveller type", ttypes)
            if chosen_types:
                filtered = filtered[filtered["Traveller Type"].astype(str).isin(chosen_types)]

    text_query = st.text_input("Search in review text", placeholder="e.g., room service, location, clean")
    if text_query and "Review Summary" in filtered.columns:
        filtered = filtered[
            filtered["Review Summary"].astype(str).str.contains(text_query, case=False, na=False)
        ]

    st.write(f"Filtered rows: {len(filtered):,}")
    st.dataframe(filtered.head(500), use_container_width=True, hide_index=True)

    # Download filtered csv
    csv = filtered.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download filtered data (CSV)",
        data=csv,
        file_name=f"{selected_name.lower().replace(' ', '_')}_filtered.csv",
        mime="text/csv",
    )


# -----------------------------
# Pipeline page
# -----------------------------
else:
    show_header()
    st.subheader("🧭 Project Pipeline & Output Semantics")

    st.markdown(
        """
### End-to-end flow
1. Input reviews are read from `hotel.xlsx`.
2. Sentiment is generated independently by:
   - **VADER** (`sentiment_score`, `sentiment`)
   - **RoBERTa** (`roberta_label`, `roberta_score`, `roberta_sentiment`)
   - **BERT** (`stars`, `sentiment_score`, `sentiment`)
3. Sarcasm heuristics produce:
   - `sarcasm`, `sarcasm_confidence`, `sarcasm_reason`, `sarcasm_type`
4. Final merge builds consensus output:
   - `vader_sentiment`, `bert_sentiment`, `roberta_sentiment`
   - `consensus_votes`, `consensus_sentiment`
"""
    )

    st.markdown("### File-level purpose")
    purpose_df = pd.DataFrame(
        [
            ["BERT.ipynb", "BERT sentiment inference with star extraction and binary mapping"],
            ["Roberta.ipynb", "RoBERTa sentiment inference with label decoding"],
            ["VADER.ipynb", "Lexicon-based sentiment scoring"],
            ["sarcasm.ipynb", "Rule-based sarcasm detection"],
            ["sarcasm(BATCH processing).ipynb", "Batch sarcasm detection for scale"],
            ["sarcasm+sentiment.ipynb", "Append sarcasm features to sentiment output"],
            ["vader+roverta+bert.ipynb", "Merge all sentiment outputs + consensus"],
        ],
        columns=["File", "Role"],
    )
    st.dataframe(purpose_df, use_container_width=True, hide_index=True)

    st.markdown("### Output File Availability")
    avail_df = pd.DataFrame(
        {
            "Output": list(DATA_FILES.keys()),
            "Path": [str(p.relative_to(PROJECT_ROOT)) for p in DATA_FILES.values()],
            "Exists": [p.exists() for p in DATA_FILES.values()],
        }
    )
    st.dataframe(avail_df, use_container_width=True, hide_index=True)
