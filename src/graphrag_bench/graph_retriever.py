import re

import numpy as np
import scipy.sparse as sp

from graphrag_bench.kg_builder import lexical_normalize_entity

_DATE_MONTH_RE = re.compile(
    r"\b(January|February|March|April|May|June|July|August|September|October|November|December|"
    r"Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)\s+(\d{1,2}),?\s+(\d{4})\b",
    re.IGNORECASE,
)
_ISO_DATE_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")

_MONTH_MAP = {
    "january": "01",
    "jan": "01",
    "february": "02",
    "feb": "02",
    "march": "03",
    "mar": "03",
    "april": "04",
    "apr": "04",
    "may": "05",
    "june": "06",
    "jun": "06",
    "july": "07",
    "jul": "07",
    "august": "08",
    "aug": "08",
    "september": "09",
    "sep": "09",
    "sept": "09",
    "october": "10",
    "oct": "10",
    "november": "11",
    "nov": "11",
    "december": "12",
    "dec": "12",
}


class GraphPPRRetriever:
    def __init__(
        self,
        kg_data: dict,
        facts: list[dict],
        nlp,
        alpha: float = 0.50,
        num_iters: int = 15,
        use_hub_idf: bool = True,
    ) -> None:
        self.kg_data = kg_data
        self.graph = kg_data["graph"]
        self.facts = facts
        self.nlp = nlp
        self.alpha = alpha
        self.num_iters = num_iters
        self.use_hub_idf = use_hub_idf

        self.nodes = list(self.graph.nodes())
        self.node_to_idx = {n: i for i, n in enumerate(self.nodes)}
        self.num_nodes = len(self.nodes)

        self.fact_indices = np.array(
            [self.node_to_idx[n] for n in self.nodes if n.startswith("F:")],
            dtype=np.int64,
        )
        self.fact_ids = np.array(
            [int(self.nodes[i].split(":")[1]) for i in self.fact_indices],
            dtype=np.int64,
        )
        self.article_indices = np.array(
            [self.node_to_idx[n] for n in self.nodes if n.startswith("A:")],
            dtype=np.int64,
        )

        self.alias_map: dict[str, str] = kg_data.get("alias_map", {})
        self.entity_to_id: dict[str, int] = kg_data["entity_to_id"]
        self.norm_entity_lookup: dict[str, int] = {}
        for name, eid in self.entity_to_id.items():
            norm = lexical_normalize_entity(name)
            if norm and norm not in self.norm_entity_lookup:
                self.norm_entity_lookup[norm] = eid
        for surf, canon in self.alias_map.items():
            if canon in self.entity_to_id:
                norm = lexical_normalize_entity(surf)
                if norm and norm not in self.norm_entity_lookup:
                    self.norm_entity_lookup[norm] = self.entity_to_id[canon]

        self.source_nodes: dict[str, str] = {}
        for n, data in self.graph.nodes(data=True):
            if data.get("node_type") == "source":
                self.source_nodes[data["name"].lower()] = n

        self.source_patterns = [
            (re.compile(r"\b" + re.escape(src_low) + r"\b", re.IGNORECASE), s_node)
            for src_low, s_node in self.source_nodes.items()
            if len(src_low) >= 3
        ]

        self.date_nodes: set[str] = {
            n for n, d in self.graph.nodes(data=True) if d.get("node_type") == "date"
        }

        self.entity_idf: dict[str, float] = {}
        n_facts = max(1, len(facts))
        for n, data in self.graph.nodes(data=True):
            if data.get("node_type") == "entity":
                freq = max(1, int(data.get("freq", 1)))
                self.entity_idf[n] = float(np.log1p(n_facts / freq)) if use_hub_idf else 1.0

        self.transition_matrix = self._build_transition_matrix()

    def _build_transition_matrix(self) -> sp.csc_matrix:
        rows: list[int] = []
        cols: list[int] = []
        vals: list[float] = []

        for u, v, data in self.graph.edges(data=True):
            ui = self.node_to_idx[u]
            vi = self.node_to_idx[v]
            w = float(data.get("weight", 1.0))
            w_uv = w * self.entity_idf.get(v, 1.0)
            w_vu = w * self.entity_idf.get(u, 1.0)
            rows.append(vi)
            cols.append(ui)
            vals.append(w_uv)
            rows.append(ui)
            cols.append(vi)
            vals.append(w_vu)

        mat = sp.coo_matrix(
            (vals, (rows, cols)), shape=(self.num_nodes, self.num_nodes), dtype=np.float32
        )
        col_sums = np.asarray(mat.sum(axis=0)).ravel()
        inv_sums = np.where(col_sums > 0, 1.0 / col_sums, 0.0).astype(np.float32)
        diag_inv = sp.diags(inv_sums)
        return (mat @ diag_inv).tocsc()

    def extract_query_seeds(
        self,
        query_text: str,
        entity_hits: list[tuple[int, float, dict]] | None = None,
        entity_sim_threshold: float = 0.65,
        seed_facts: list[tuple[int, float]] | None = None,
    ) -> tuple[np.ndarray, list[str], list[str]]:
        v = np.zeros(self.num_nodes, dtype=np.float32)
        matched_entity_nodes: list[str] = []
        matched_source_names: list[str] = []

        doc = self.nlp(query_text)
        cand_phrases: list[str] = [ent.text for ent in doc.ents]
        for chunk in doc.noun_chunks:
            if len(chunk.text) >= 3:
                cand_phrases.append(chunk.text)

        for phrase in cand_phrases:
            norm = lexical_normalize_entity(phrase)
            if norm in self.norm_entity_lookup:
                eid = self.norm_entity_lookup[norm]
                e_node = f"E:{eid}"
                if e_node in self.node_to_idx:
                    idx = self.node_to_idx[e_node]
                    weight = 1.5 * self.entity_idf.get(e_node, 1.0)
                    v[idx] = max(v[idx], weight)
                    if e_node not in matched_entity_nodes:
                        matched_entity_nodes.append(e_node)

        if entity_hits:
            for eid, sim, _payload in entity_hits:
                if sim < entity_sim_threshold:
                    continue
                e_node = f"E:{eid}"
                if e_node in self.node_to_idx:
                    idx = self.node_to_idx[e_node]
                    weight = float(sim) * self.entity_idf.get(e_node, 1.0)
                    v[idx] = max(v[idx], weight)
                    if e_node not in matched_entity_nodes:
                        matched_entity_nodes.append(e_node)

        for pattern, s_node in self.source_patterns:
            if pattern.search(query_text) and s_node in self.node_to_idx:
                v[self.node_to_idx[s_node]] += 1.2
                matched_source_names.append(self.graph.nodes[s_node]["name"])

        for m in _ISO_DATE_RE.finditer(query_text):
            d_node = f"D:{m.group(1)}"
            if d_node in self.date_nodes and d_node in self.node_to_idx:
                v[self.node_to_idx[d_node]] += 1.2

        for m in _DATE_MONTH_RE.finditer(query_text):
            mon = _MONTH_MAP.get(m.group(1).lower(), "01")
            day = m.group(2).zfill(2)
            year = m.group(3)
            d_node = f"D:{year}-{mon}-{day}"
            if d_node in self.date_nodes and d_node in self.node_to_idx:
                v[self.node_to_idx[d_node]] += 1.2

        if seed_facts:
            for fid, score in seed_facts:
                f_node = f"F:{fid}"
                if f_node in self.node_to_idx:
                    v[self.node_to_idx[f_node]] += max(0.2, float(score))

        total = float(v.sum())
        if total > 0:
            v /= total
        return v, matched_entity_nodes, matched_source_names

    def run_ppr(self, personalization: np.ndarray) -> np.ndarray:
        if float(personalization.sum()) == 0.0:
            return np.zeros(self.num_nodes, dtype=np.float32)
        r = personalization.copy()
        one_minus_alpha = np.float32(1.0 - self.alpha)
        alpha_v = np.float32(self.alpha) * personalization
        for _ in range(self.num_iters):
            r = alpha_v + one_minus_alpha * (self.transition_matrix @ r)
        return r

    def retrieve(
        self,
        query_text: str,
        entity_hits: list[tuple[int, float, dict]] | None = None,
        seed_facts: list[tuple[int, float]] | None = None,
        limit: int = 24,
    ) -> dict:
        v, matched_entities, matched_sources = self.extract_query_seeds(
            query_text=query_text,
            entity_hits=entity_hits,
            seed_facts=seed_facts,
        )
        r = self.run_ppr(v)
        fact_scores = r[self.fact_indices]
        k = min(limit, len(fact_scores))
        if k == 0 or float(fact_scores.max()) == 0.0:
            return {
                "fact_hits": [],
                "triples": [],
                "matched_entities": [self.graph.nodes[n]["name"] for n in matched_entities],
                "matched_sources": matched_sources,
            }

        top_local = np.argpartition(fact_scores, -k)[-k:]
        top_local = top_local[np.argsort(fact_scores[top_local])[::-1]]
        fact_hits = [
            (int(self.fact_ids[i]), float(fact_scores[i]))
            for i in top_local
            if fact_scores[i] > 0.0
        ]

        top_fact_set = {fid for fid, _ in fact_hits[:6]}
        triples = self._extract_bridge_triples(matched_entities, top_fact_set, max_triples=3)
        return {
            "fact_hits": fact_hits,
            "triples": triples,
            "matched_entities": [self.graph.nodes[n]["name"] for n in matched_entities],
            "matched_sources": matched_sources,
        }

    def _extract_bridge_triples(
        self,
        seed_entity_nodes: list[str],
        top_fact_ids: set[int],
        max_triples: int = 3,
    ) -> list[str]:
        cand_triples: list[tuple[int, str]] = []
        seen: set[str] = set()
        target_entities: set[str] = set(seed_entity_nodes[:6])
        for fid in top_fact_ids:
            f_node = f"F:{fid}"
            if f_node in self.graph:
                for nbr in self.graph.neighbors(f_node):
                    if nbr.startswith("E:"):
                        target_entities.add(nbr)

        for e_node in target_entities:
            if e_node not in self.graph:
                continue
            for nbr in self.graph.neighbors(e_node):
                if not nbr.startswith("E:"):
                    continue
                edge_data = self.graph[e_node][nbr]
                if edge_data.get("rel_type") != "SVO_RELATION":
                    continue
                preds = edge_data.get("predicates") or []
                fids = set(edge_data.get("fact_ids") or [])
                overlap = len(fids & top_fact_ids)
                if not preds:
                    continue
                src_name = self.graph.nodes[e_node]["name"]
                dst_name = self.graph.nodes[nbr]["name"]
                text = f"({src_name}, {preds[0]}, {dst_name})"
                rev_text = f"({dst_name}, {preds[0]}, {src_name})"
                if text not in seen and rev_text not in seen:
                    seen.add(text)
                    cand_triples.append((overlap, text))

        cand_triples.sort(key=lambda x: x[0], reverse=True)
        return [t for _, t in cand_triples[:max_triples]]
