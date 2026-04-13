"""Gradio UI for Aletheia — three-tab dashboard.

Tab 1: Run Analysis   — trigger pipeline, view sentiment charts + post table
Tab 2: Interaction Graph — NetworkX graph coloured by Louvain community
Tab 3: Provenance Log — JSON audit log with download button
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import gradio as gr
import matplotlib
import matplotlib.pyplot as plt
import pandas as pd

matplotlib.use("Agg")  # headless rendering

from aletheia.config import DEFAULT_LIMIT, DEFAULT_QUERY, DEFAULT_SUBREDDIT, OUTPUT_DIR

# ── Palette ───────────────────────────────────────────────────────────────────
LEMON = "#c8e06b"   # lemon green  → POSITIVE sentiment
PINK  = "#f4a7b9"   # pastel pink  → NEGATIVE sentiment
BG    = "#e8e4f3"   # pastel lavender page background

_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Lora:wght@400;600&display=swap');

body, .gradio-container, .gr-block, label, .gr-form, .tabitem,
button, input, textarea, select, .gr-markdown, .gr-dataframe {
    font-family: Georgia, 'Lora', serif !important;
}

.gradio-container {
    background-color: """ + BG + """ !important;
}

.gr-button-primary {
    background: linear-gradient(135deg, """ + PINK + """, """ + LEMON + """) !important;
    color: #4a4a4a !important;
    border: none !important;
    font-family: Georgia, serif !important;
}

.gr-tab-item.selected, .tab-nav button.selected {
    border-bottom: 2px solid """ + PINK + """ !important;
    color: #4a4a4a !important;
}
"""
from aletheia.orchestrator import TrendLensOrchestrator

# ── Orchestrator is a singleton for the process — keeps model cached ──────────
_orch: Optional[TrendLensOrchestrator] = None


def get_orchestrator() -> TrendLensOrchestrator:
    global _orch
    if _orch is None:
        _orch = TrendLensOrchestrator()
    return _orch


# ── Pipeline runner ───────────────────────────────────────────────────────────

def run_pipeline(
    subreddit: str, query: str, limit: int
) -> Tuple[plt.Figure, plt.Figure, pd.DataFrame, str, plt.Figure, str, str]:
    """Run the full pipeline and return all UI outputs."""
    orch = get_orchestrator()
    data = orch.run(subreddit=subreddit.strip() or "politics", query=query.strip(), limit=int(limit))

    posts = data.get("posts", [])
    safety = data.get("safety_report", {})
    graph = data.get("graph")
    communities = data.get("communities", {})
    stats = data.get("stats", {})
    prov = data.get("provenance", {})

    # ── Sentiment bar chart ───────────────────────────────────────────────────
    fig_bar = _sentiment_bar(posts)

    # ── Sentiment over time ───────────────────────────────────────────────────
    fig_time = _sentiment_over_time(posts)

    # ── Top-10 posts table ────────────────────────────────────────────────────
    df_top = _top_posts_df(posts)

    # ── Safety status string ──────────────────────────────────────────────────
    status = (
        f"Scrubbed {safety.get('pii_removed', 0)} PII instances | "
        f"Filtered {safety.get('toxic_filtered', 0)} toxic posts | "
        f"Anonymized {safety.get('anonymized', 0)} authors | "
        f"Method: {safety.get('toxicity_method', 'n/a')}"
    )

    # ── Interaction graph figure ──────────────────────────────────────────────
    fig_graph = _draw_graph(graph, communities, stats)

    # ── Graph stats string ────────────────────────────────────────────────────
    graph_stats = (
        f"Nodes: {stats.get('nodes', 0)}  |  "
        f"Edges: {stats.get('edges', 0)}  |  "
        f"Communities: {stats.get('num_communities', 0)}"
    )

    # ── Provenance JSON ───────────────────────────────────────────────────────
    prov_json = json.dumps(prov, indent=2, default=str)

    return fig_bar, fig_time, df_top, status, fig_graph, graph_stats, prov_json


# ── Chart helpers ─────────────────────────────────────────────────────────────

def _sentiment_bar(posts: list) -> plt.Figure:
    counts = {"POSITIVE": 0, "NEGATIVE": 0}
    for p in posts:
        label = p.get("sentiment", "NEGATIVE")
        counts[label] = counts.get(label, 0) + 1

    fig, ax = plt.subplots(figsize=(5, 3), facecolor=BG)
    ax.set_facecolor(BG)
    colors = [LEMON, PINK]  # POSITIVE → lemon green, NEGATIVE → pink
    bars = ax.bar(list(counts.keys()), list(counts.values()), color=colors, width=0.45,
                  edgecolor="white", linewidth=1.2)
    ax.set_title("Sentiment Distribution", fontfamily="Georgia", fontsize=13, pad=10, color="#4a4a4a")
    ax.set_ylabel("Post count", fontfamily="Georgia", color="#4a4a4a")
    ax.tick_params(colors="#4a4a4a", labelsize=10)
    for spine in ax.spines.values():
        spine.set_edgecolor("#cdc6e8")
    fig.tight_layout()
    return fig


def _sentiment_over_time(posts: list) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(6, 3), facecolor=BG)
    ax.set_facecolor(BG)
    ts_posts = [p for p in posts if p.get("created_utc")]
    if not ts_posts:
        ax.text(0.5, 0.5, "No timestamp data", ha="center", va="center",
                fontfamily="Georgia", color="#4a4a4a")
        return fig

    df = pd.DataFrame(ts_posts)
    df["created_utc"] = pd.to_numeric(df["created_utc"], errors="coerce")
    df["dt"] = pd.to_datetime(df["created_utc"], unit="s", utc=True)
    df = df.set_index("dt").sort_index()

    for label, color in [("POSITIVE", LEMON), ("NEGATIVE", PINK)]:
        sub = df[df["sentiment"] == label].resample("6h").size()
        ax.plot(sub.index, sub.values, label=label, color=color, linewidth=2,
                marker="o", markersize=3)

    ax.set_title("Sentiment Over Time (6-h buckets)", fontfamily="Georgia",
                 fontsize=13, pad=10, color="#4a4a4a")
    ax.set_ylabel("Post count", fontfamily="Georgia", color="#4a4a4a")
    ax.tick_params(colors="#4a4a4a", labelsize=9)
    for spine in ax.spines.values():
        spine.set_edgecolor("#cdc6e8")
    ax.legend(prop={"family": "Georgia", "size": 9})
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig


def _top_posts_df(posts: list) -> pd.DataFrame:
    if not posts:
        return pd.DataFrame(columns=["score", "sentiment", "confidence", "body"])

    df = pd.DataFrame(posts)
    cols = [c for c in ["score", "sentiment", "confidence", "body"] if c in df.columns]
    df = df[cols].sort_values("score", ascending=False).head(10).copy()
    if "body" in df.columns:
        df["body"] = df["body"].str.slice(0, 140)
    return df.reset_index(drop=True)


def _draw_graph(graph: Any, communities: Dict, stats: Dict) -> plt.Figure:
    import networkx as nx

    fig, ax = plt.subplots(figsize=(7, 5), facecolor="#fdf6f0")
    ax.set_facecolor("#fdf6f0")

    if graph is None or graph.number_of_nodes() == 0:
        ax.text(0.5, 0.5, "No graph data", ha="center", va="center",
                fontsize=12, fontfamily="Georgia", color="#4a4a4a")
        ax.axis("off")
        return fig

    # Limit to 200 nodes for performance
    if graph.number_of_nodes() > 200:
        top_nodes = sorted(graph.degree, key=lambda x: x[1], reverse=True)[:200]
        nodes = [n for n, _ in top_nodes]
        G = graph.subgraph(nodes)
    else:
        G = graph

    node_colors = [communities.get(n, 0) for n in G.nodes()]
    pos = nx.spring_layout(G, seed=42, k=0.5)

    nx.draw_networkx(
        G,
        pos=pos,
        ax=ax,
        node_color=node_colors,
        cmap=plt.cm.Pastel1,
        node_size=45,
        with_labels=False,
        edge_color="#cdc6e8",
        width=0.5,
        alpha=0.9,
    )
    ax.set_title(
        f"Interaction Graph — {stats.get('nodes', 0)} nodes, "
        f"{stats.get('edges', 0)} edges, "
        f"{stats.get('num_communities', 0)} communities",
        fontfamily="Georgia", fontsize=13, pad=10, color="#4a4a4a",
    )
    ax.axis("off")
    fig.tight_layout()
    return fig


# ── Gradio UI ─────────────────────────────────────────────────────────────────

def build_ui() -> gr.Blocks:
    theme = gr.themes.Soft(
        primary_hue=gr.themes.colors.pink,
        neutral_hue=gr.themes.colors.stone,
        font=[gr.themes.GoogleFont("Lora"), "Georgia", "serif"],
    ).set(
        body_background_fill=BG,
        block_background_fill="#f0edf9",
        border_color_primary="#cdc6e8",
        shadow_drop="0 2px 8px rgba(0,0,0,0.06)",
    )
    with gr.Blocks(title="Aletheia — Reddit Trend Lens", theme=theme, css=_CSS) as demo:
        gr.Markdown("# Aletheia — Reddit Sentiment & Trend Analysis")
        gr.Markdown(
            "Multi-agent pipeline: **Fetch → Safety (PII/Toxicity) → Sentiment → Graph**"
        )

        # ── Shared state ──────────────────────────────────────────────────────
        prov_state = gr.State("")

        with gr.Tabs():

            # ── Tab 1: Run Analysis ───────────────────────────────────────────
            with gr.Tab("Run Analysis"):
                with gr.Row():
                    with gr.Column(scale=1):
                        inp_subreddit = gr.Textbox(
                            label="Subreddit", value=DEFAULT_SUBREDDIT, placeholder="politics"
                        )
                        inp_query = gr.Textbox(
                            label="Search query (optional)", value=DEFAULT_QUERY
                        )
                        inp_limit = gr.Slider(
                            minimum=50, maximum=500, step=50,
                            value=DEFAULT_LIMIT, label="Post limit"
                        )
                        btn_run = gr.Button("Run Pipeline", variant="primary")
                        out_status = gr.Textbox(label="Safety report", interactive=False)

                    with gr.Column(scale=2):
                        out_bar = gr.Plot(label="Sentiment distribution")
                        out_time = gr.Plot(label="Sentiment over time")

                out_table = gr.DataFrame(label="Top 10 posts by score", wrap=True)

                # ── Graph outputs (hidden in tab 2 but computed here) ─────────
                out_graph_fig = gr.State()
                out_graph_stats = gr.State()

                btn_run.click(
                    fn=run_pipeline,
                    inputs=[inp_subreddit, inp_query, inp_limit],
                    outputs=[
                        out_bar, out_time, out_table, out_status,
                        out_graph_fig, out_graph_stats, prov_state,
                    ],
                )

            # ── Tab 2: Interaction Graph ──────────────────────────────────────
            with gr.Tab("Interaction Graph"):
                gr.Markdown("*Run the pipeline in Tab 1 first, then switch here.*")
                graph_plot = gr.Plot(label="Author interaction graph (Louvain communities)")
                graph_stats_box = gr.Textbox(label="Graph statistics", interactive=False)

                # Refresh button to pull latest results from state
                btn_refresh_graph = gr.Button("Refresh Graph")
                btn_refresh_graph.click(
                    fn=lambda fig, stats: (fig, stats),
                    inputs=[out_graph_fig, out_graph_stats],
                    outputs=[graph_plot, graph_stats_box],
                )

            # ── Tab 3: Provenance Log ─────────────────────────────────────────
            with gr.Tab("Provenance Log"):
                gr.Markdown("*Audit trail for the most recent pipeline run.*")
                prov_viewer = gr.Code(
                    label="Provenance JSON", language="json", interactive=False
                )
                btn_load_prov = gr.Button("Load Latest Provenance")

                def load_prov(prov_json: str) -> str:
                    if prov_json:
                        return prov_json
                    # Fallback: load from disk
                    files = sorted(OUTPUT_DIR.glob("provenance_*.json"), key=lambda p: p.stat().st_mtime)
                    if files:
                        return files[-1].read_text(encoding="utf-8")
                    return '{"message": "No provenance log found. Run the pipeline first."}'

                btn_load_prov.click(
                    fn=load_prov,
                    inputs=[prov_state],
                    outputs=[prov_viewer],
                )

    return demo


if __name__ == "__main__":
    ui = build_ui()
    ui.launch(share=False)
