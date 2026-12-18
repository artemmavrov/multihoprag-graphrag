import json
from pathlib import Path

import matplotlib.pyplot as plt
import mlflow
import networkx as nx
import numpy as np
import seaborn as sns
from pyvis.network import Network

from graphrag_bench.config import Settings
from graphrag_bench.metrics import compute_pareto_frontier

sns.set_theme(style="whitegrid", context="notebook")

_SHORT_LABELS = {
    "01_baseline_vector_chunks512_k6": "Vector-512 (k=6)",
    "02_baseline_vector_chunks512_k10": "Vector-512 (k=10)",
    "03_vector_chunks256_meta_k6": "Vector-256+Meta",
    "04_bm25_chunks256_meta_k6": "BM25-256+Meta",
    "05_hybrid_vector_bm25_rrf_k6": "Vector+BM25 RRF",
    "06_graphrag_pure_raw_k6": "Pure Graph (Raw)",
    "07_graphrag_pure_dedup_pruned_k6": "Pure Graph (Dedup)",
    "08_graphrag_community_k6": "Community Graph",
    "09_hybrid_graph_vector_pruned_k6": "Graph+Vector",
    "10_hybrid_graph_vector_bm25_pruned_k6": "3-Way Hybrid",
    "11_hybrid_graph_rerank_diverse_k4": "Graph+Rerank (k=4)",
    "12_hybrid_graph_rerank_diverse_k6": "Graph+Rerank (k=6)",
    "13_hybrid_graph_rerank_diverse_k10": "Graph+Rerank (k=10)",
    "14_pareto_champion_k4_nullgate": "Champion+Gate (k=4)",
    "15_pareto_champion_k6_nullgate": "Champion+Gate (k=6)",
    "16_pareto_champion_k10_nullgate": "Champion+Gate (k=10)",
}

_CATEGORY_COLORS = {
    "Vector Baseline": "#6c757d",
    "Vector Meta": "#495057",
    "BM25": "#adb5bd",
    "Vector+BM25": "#0dcaf0",
    "Pure GraphRAG (Raw)": "#fd7e14",
    "Pure GraphRAG (Dedup)": "#f59f00",
    "Community GraphRAG": "#ae3ec9",
    "Hybrid Graph+Vector": "#339af0",
    "3-Way Hybrid": "#1c7ed6",
    "Hybrid Graph+Rerank": "#20c997",
    "Pareto Champion (Graph+NullGate)": "#e03131",
}


def generate_all_visualizations(settings: Settings, dedup_kg: dict | None = None) -> list[Path]:
    exp_path = settings.artifacts_dir / "experiment_results.json"
    curve_path = settings.artifacts_dir / "null_gate_curve.json"
    payload = json.loads(exp_path.read_text(encoding="utf-8"))
    results: list[dict] = payload["experiments"]

    generated: list[Path] = []
    generated.append(
        _plot_pareto_pair(
            results,
            y1_key="doc_recall",
            y1_label="Document Recall@k",
            y2_key="fact_recall",
            y2_label="Fact Recall@k",
            title="Pareto Optimality: Retrieval Recall vs Average Context Tokens per Query",
            out_path=settings.artifacts_dir / "pareto_recall_vs_tokens.png",
        )
    )
    generated.append(
        _plot_pareto_pair(
            results,
            y1_key="mrr",
            y1_label="MRR@k",
            y2_key="all_evidence_hit",
            y2_label="All-Evidence Multi-Hop Hit@k",
            title="Pareto Optimality: Ranking Quality & Multi-Hop Coverage vs Token Cost",
            out_path=settings.artifacts_dir / "pareto_mrr_vs_tokens.png",
        )
    )
    generated.append(
        _plot_query_type_breakdown(
            results,
            out_path=settings.artifacts_dir / "breakdown_by_query_type.png",
        )
    )
    generated.append(
        _plot_token_ablation(
            results,
            out_path=settings.artifacts_dir / "token_optimization_ablation.png",
        )
    )
    if curve_path.exists():
        curve_data = json.loads(curve_path.read_text(encoding="utf-8"))
        generated.append(
            _plot_null_gate_curve(
                curve_data,
                out_path=settings.artifacts_dir / "null_query_gate_curve.png",
            )
        )
    if dedup_kg is not None:
        png_p, html_p = _plot_kg_subgraph(dedup_kg, settings.artifacts_dir)
        generated.extend([png_p, html_p])

    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(settings.mlflow_experiment_name)
    with mlflow.start_run(run_name="00_summary_and_visualizations"):
        mlflow.log_params(payload.get("kg_stats", {}))
        for p in generated:
            if p.exists():
                mlflow.log_artifact(str(p))
        if exp_path.exists():
            mlflow.log_artifact(str(exp_path))

    return generated


def _plot_pareto_pair(
    results: list[dict],
    y1_key: str,
    y1_label: str,
    y2_key: str,
    y2_label: str,
    title: str,
    out_path: Path,
) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.8), dpi=300)
    panels = [(axes[0], y1_key, y1_label), (axes[1], y2_key, y2_label)]

    for ax, y_key, y_label in panels:
        frontier = compute_pareto_frontier(results, x_key="avg_context_tokens", y_key=y_key)
        frontier_names = {r["name"] for r in frontier}

        seen_cats: set[str] = set()
        for r in results:
            cat = r["category"]
            color = _CATEGORY_COLORS.get(cat, "#343a40")
            is_pf = r["name"] in frontier_names
            marker = "*" if "Champion" in cat else ("D" if is_pf else "o")
            size = 240 if "Champion" in cat else (120 if is_pf else 85)
            label = cat if cat not in seen_cats else None
            seen_cats.add(cat)
            ax.scatter(
                r["avg_context_tokens"],
                r[y_key],
                c=color,
                s=size,
                marker=marker,
                edgecolors="black" if is_pf else "white",
                linewidths=1.2 if is_pf else 0.7,
                alpha=0.92,
                label=label,
                zorder=4 if is_pf else 3,
            )

        if len(frontier) >= 2:
            fx = [r["avg_context_tokens"] for r in frontier]
            fy = [r[y_key] for r in frontier]
            ax.plot(
                fx,
                fy,
                linestyle="--",
                color="#e03131",
                linewidth=2.0,
                label="Pareto Frontier",
                zorder=2,
            )

        offset_map = {
            "01_baseline_vector_chunks512_k6": (-20, 14),
            "02_baseline_vector_chunks512_k10": (-80, -18),
            "04_bm25_chunks256_meta_k6": (12, 8),
            "05_hybrid_vector_bm25_rrf_k6": (12, -14),
            "06_graphrag_pure_raw_k6": (-35, 14),
            "07_graphrag_pure_dedup_pruned_k6": (12, 12),
            "10_hybrid_graph_vector_bm25_pruned_k6": (42, -26),
            "11_hybrid_graph_rerank_diverse_k4": (52, -14),
            "12_hybrid_graph_rerank_diverse_k6": (62, 10),
            "13_hybrid_graph_rerank_diverse_k10": (25, 16),
            "14_pareto_champion_k4_nullgate": (-8, -28),
            "15_pareto_champion_k6_nullgate": (54, -4),
            "16_pareto_champion_k10_nullgate": (46, -16),
        }
        for r in results:
            if r["name"] in offset_map or r["name"] in frontier_names:
                short = _SHORT_LABELS.get(r["name"], r["name"])
                dx, dy = offset_map.get(r["name"], (15, 8))
                ax.annotate(
                    short,
                    (r["avg_context_tokens"], r[y_key]),
                    xytext=(dx, dy),
                    textcoords="offset points",
                    fontsize=7.6,
                    fontweight="bold" if r["name"] in frontier_names else "normal",
                    arrowprops={"arrowstyle": "-", "color": "#868e96", "lw": 0.6},
                )

        ax.set_xlabel("Average Context Tokens per Query (cl100k_base)", fontsize=10.5)
        ax.set_ylabel(y_label, fontsize=10.5)
        ax.set_title(f"{y_label} vs Token Cost", fontsize=11.5, fontweight="bold")
        ax.grid(True, linestyle=":", alpha=0.6)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=4,
        fontsize=8.5,
        frameon=True,
        bbox_to_anchor=(0.5, -0.02),
    )
    fig.suptitle(title, fontsize=13.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0.08, 1, 0.94])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_query_type_breakdown(results: list[dict], out_path: Path) -> Path:
    selected_names = [
        "01_baseline_vector_chunks512_k6",
        "05_hybrid_vector_bm25_rrf_k6",
        "07_graphrag_pure_dedup_pruned_k6",
        "10_hybrid_graph_vector_bm25_pruned_k6",
        "15_pareto_champion_k6_nullgate",
    ]
    by_name = {r["name"]: r for r in results}
    chosen = [by_name[n] for n in selected_names if n in by_name]

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.8), dpi=300)
    q_types = ["inference_query", "comparison_query", "temporal_query"]
    x = np.arange(len(q_types))
    width = 0.15

    for idx, r in enumerate(chosen):
        vals = [r["by_question_type"][qt]["doc_recall"] for qt in q_types]
        offset = (idx - (len(chosen) - 1) / 2.0) * width
        color = _CATEGORY_COLORS.get(r["category"], "#495057")
        bars = axes[0].bar(
            x + offset, vals, width, label=_SHORT_LABELS.get(r["name"], r["name"]), color=color
        )
        for b in bars:
            h = b.get_height()
            axes[0].text(
                b.get_x() + b.get_width() / 2,
                h + 0.01,
                f"{h:.2f}",
                ha="center",
                va="bottom",
                fontsize=7,
            )

    axes[0].set_xticks(x)
    axes[0].set_xticklabels(["Inference", "Comparison", "Temporal"], fontsize=10.5)
    axes[0].set_ylim(0, 1.08)
    axes[0].set_ylabel("Document Recall@6", fontsize=10.5)
    axes[0].set_title("Multi-Hop Document Recall by Query Type", fontsize=11.5, fontweight="bold")
    axes[0].legend(fontsize=8, loc="upper right")

    names_short = [_SHORT_LABELS.get(r["name"], r["name"]) for r in chosen]
    null_rej = [r["null_rejection_rate"] for r in chosen]
    false_rej = [r["false_rejection_rate"] for r in chosen]
    x2 = np.arange(len(chosen))
    b1 = axes[1].bar(x2 - 0.18, null_rej, 0.34, label="Null Query Rejection Rate", color="#2f9e44")
    b2 = axes[1].bar(
        x2 + 0.18, false_rej, 0.34, label="False Rejection Rate (Non-Null)", color="#fa5252"
    )
    for b in list(b1) + list(b2):
        h = b.get_height()
        axes[1].text(
            b.get_x() + b.get_width() / 2,
            h + 0.015,
            f"{h:.2f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(names_short, rotation=18, ha="right", fontsize=9)
    axes[1].set_ylim(0, 1.08)
    axes[1].set_ylabel("Rate", fontsize=10.5)
    axes[1].set_title(
        "Abstention Performance on Null Queries (N=301)", fontsize=11.5, fontweight="bold"
    )
    axes[1].legend(fontsize=8.5, loc="upper left")

    fig.suptitle(
        "MultiHopRAG Query-Type Breakdown & Null-Query Abstention", fontsize=13.5, fontweight="bold"
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_token_ablation(results: list[dict], out_path: Path) -> Path:
    stages = [
        "01_baseline_vector_chunks512_k6",
        "06_graphrag_pure_raw_k6",
        "03_vector_chunks256_meta_k6",
        "07_graphrag_pure_dedup_pruned_k6",
        "12_hybrid_graph_rerank_diverse_k6",
        "15_pareto_champion_k6_nullgate",
    ]
    by_name = {r["name"]: r for r in results}
    chosen = [by_name[s] for s in stages if s in by_name]

    labels = [_SHORT_LABELS.get(r["name"], r["name"]) for r in chosen]
    tokens = [r["avg_context_tokens"] for r in chosen]
    recalls = [r["doc_recall"] for r in chosen]
    colors = [_CATEGORY_COLORS.get(r["category"], "#495057") for r in chosen]

    fig, ax1 = plt.subplots(figsize=(12.5, 5.8), dpi=300)
    x = np.arange(len(chosen))
    bars = ax1.bar(
        x, tokens, width=0.55, color=colors, alpha=0.88, edgecolor="black", linewidth=0.7
    )
    ax1.set_ylabel("Average Context Tokens per Query", fontsize=11, color="#212529")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=16, ha="right", fontsize=9.5)

    base_tok = tokens[0] if tokens else 1.0
    for b, tok in zip(bars, tokens, strict=True):
        pct = (1.0 - tok / base_tok) * 100.0
        txt = f"{tok:.0f} tok" if pct <= 0 else f"{tok:.0f}\n(-{pct:.0f}%)"
        ax1.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + 45,
            txt,
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )

    ax2 = ax1.twinx()
    ax2.plot(
        x, recalls, color="#1864ab", marker="o", linewidth=2.4, markersize=8, label="Doc Recall@6"
    )
    ax2.set_ylabel("Document Recall@6", fontsize=11, color="#1864ab")
    ax2.set_ylim(0.0, 1.05)
    for xi, rec in enumerate(recalls):
        y_off = -0.055 if xi == 2 else 0.032
        ax2.text(
            xi,
            rec + y_off,
            f"{rec:.3f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            color="#1864ab",
            fontweight="bold",
        )

    ax1.set_ylim(0, max(tokens) * 1.18)
    ax1.set_title(
        "Context Token Optimization Ablation vs Retrieval Quality (k=6)",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_null_gate_curve(curve_data: dict, out_path: Path) -> Path:
    sweep = curve_data.get("sweep", [])
    best_thr = float(curve_data.get("best_threshold", 0.5))
    thrs = [r["threshold"] for r in sweep]
    null_rej = [r["null_rejection_rate"] for r in sweep]
    non_null_ret = [r["non_null_retention_rate"] for r in sweep]
    f1s = [r["f1"] for r in sweep]
    avg_toks = [r["avg_tokens"] for r in sweep]

    fig, ax1 = plt.subplots(figsize=(11, 5.5), dpi=300)
    ax1.plot(thrs, null_rej, label="Null Rejection Rate (Recall)", color="#2f9e44", linewidth=2.2)
    ax1.plot(thrs, non_null_ret, label="Non-Null Retention Rate", color="#1971c2", linewidth=2.2)
    ax1.plot(thrs, f1s, label="Null Gate F1", color="#f08c00", linewidth=2.2, linestyle="-.")
    ax1.axvline(
        best_thr,
        color="#e03131",
        linestyle="--",
        linewidth=1.8,
        label=f"Selected Threshold ({best_thr:.2f})",
    )
    ax1.set_xlabel("Abstention Probability Threshold (OOF Logistic Regression)", fontsize=10.5)
    ax1.set_ylabel("Rate / Score", fontsize=10.5)
    ax1.set_ylim(0.0, 1.05)

    ax2 = ax1.twinx()
    ax2.plot(
        thrs, avg_toks, label="Avg Context Tokens", color="#862e9c", linewidth=1.8, linestyle=":"
    )
    ax2.set_ylabel("Average Context Tokens per Query", fontsize=10.5, color="#862e9c")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="lower left", fontsize=8.5)
    ax1.set_title(
        "Early-Exit Null Query Gate: Tradeoff Curve (5-Fold OOF)", fontsize=12.5, fontweight="bold"
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_kg_subgraph(dedup_kg: dict, artifacts_dir: Path) -> tuple[Path, Path]:
    g: nx.Graph = dedup_kg["graph"]
    svo_deg: dict[str, int] = {}
    for n, d in g.nodes(data=True):
        if d.get("node_type") == "entity" and d.get("label") in {"ORG", "PERSON"}:
            svo_count = sum(
                1 for nbr in g.neighbors(n) if g[n][nbr].get("rel_type") == "SVO_RELATION"
            )
            if 5 <= svo_count <= 45:
                svo_deg[n] = svo_count * int(d.get("freq", 1))

    center = (
        max(svo_deg, key=svo_deg.get)
        if svo_deg
        else next(
            (n for n, d in g.nodes(data=True) if d.get("node_type") == "entity"),
            None,
        )
    )

    sub_nodes: set[str] = set()
    if center is not None:
        sub_nodes.add(center)
        ent_nbrs = [
            nbr
            for nbr in g.neighbors(center)
            if nbr.startswith("E:") and g[center][nbr].get("rel_type") == "SVO_RELATION"
        ]
        if not ent_nbrs:
            ent_nbrs = [nbr for nbr in g.neighbors(center) if nbr.startswith("E:")]
        ent_nbrs = sorted(ent_nbrs, key=lambda n: g.nodes[n].get("freq", 1), reverse=True)[:14]
        sub_nodes.update(ent_nbrs)

        art_added = 0
        virtual_edges: list[tuple[str, str]] = []
        for en in [center] + ent_nbrs[:6]:
            for fn in g.neighbors(en):
                if fn.startswith("F:"):
                    for an in g.neighbors(fn):
                        if an.startswith("A:") and art_added < 5 and an not in sub_nodes:
                            sub_nodes.add(an)
                            virtual_edges.append((en, an))
                            art_added += 1
                            for sn in g.neighbors(an):
                                if sn.startswith("S:"):
                                    sub_nodes.add(sn)

    sub = g.subgraph(sub_nodes).copy()
    for en, an in virtual_edges if center is not None else []:
        if not sub.has_edge(en, an):
            sub.add_edge(en, an, rel_type="MENTIONED_IN", weight=0.6)
    png_path = artifacts_dir / "kg_subgraph_sample.png"
    html_path = artifacts_dir / "kg_interactive.html"

    fig, ax = plt.subplots(figsize=(12, 8.5), dpi=300)
    pos = nx.spring_layout(sub, k=0.95, seed=42)
    node_colors = []
    node_sizes = []
    labels = {}
    for n, d in sub.nodes(data=True):
        nt = d.get("node_type")
        if n == center:
            node_colors.append("#e03131")
            node_sizes.append(950)
            labels[n] = d.get("name", n)
        elif nt == "entity":
            node_colors.append("#1971c2")
            node_sizes.append(480)
            labels[n] = d.get("name", n)
        elif nt == "source":
            node_colors.append("#2f9e44")
            node_sizes.append(550)
            labels[n] = d.get("name", n)
        else:
            node_colors.append("#f59f00")
            node_sizes.append(260)
            labels[n] = d.get("title", n)[:24] + "..."

    nx.draw_networkx_edges(sub, pos, ax=ax, alpha=0.45, edge_color="#868e96", width=1.2)
    nx.draw_networkx_nodes(
        sub,
        pos,
        ax=ax,
        node_color=node_colors,
        node_size=node_sizes,
        edgecolors="white",
        linewidths=1.2,
    )
    nx.draw_networkx_labels(sub, pos, labels=labels, ax=ax, font_size=7.5, font_weight="bold")

    edge_labels = {}
    for u, v, d in sub.edges(data=True):
        if d.get("rel_type") == "SVO_RELATION" and d.get("predicates"):
            edge_labels[(u, v)] = d["predicates"][0]
    nx.draw_networkx_edge_labels(
        sub, pos, edge_labels=edge_labels, ax=ax, font_size=6.5, font_color="#495057"
    )

    center_name = g.nodes[center].get("name", "") if center else "Sample"
    ax.set_title(
        f"Deduplicated Knowledge Graph Subgraph around '{center_name}'\n"
        "(Red: Anchor Entity | Blue: Related Entities | Green: News Sources | Orange: Articles)",
        fontsize=11.5,
        fontweight="bold",
    )
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    net = Network(height="750px", width="100%", bgcolor="#ffffff", font_color="#212529")
    for n, d in sub.nodes(data=True):
        nt = d.get("node_type")
        color = (
            "#e03131"
            if n == center
            else ("#1971c2" if nt == "entity" else ("#2f9e44" if nt == "source" else "#f59f00"))
        )
        label = d.get("name") or d.get("title", n)[:32]
        net.add_node(n, label=label, color=color, title=f"{nt}: {label}")
    for u, v, d in sub.edges(data=True):
        rel = (
            d.get("predicates", [d.get("rel_type", "")])[0]
            if d.get("predicates")
            else d.get("rel_type", "")
        )
        net.add_edge(u, v, title=rel, label=rel if d.get("rel_type") == "SVO_RELATION" else "")
    net.save_graph(str(html_path))

    return png_path, html_path
