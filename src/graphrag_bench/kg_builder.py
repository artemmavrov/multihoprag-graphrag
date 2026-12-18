import json
import pickle
import re
from collections import Counter, defaultdict
from pathlib import Path

import networkx as nx
import numpy as np

from graphrag_bench.data_loader import fix_mojibake
from graphrag_bench.tokens import count_tokens

_ALLOWED_NER = {
    "PERSON",
    "ORG",
    "GPE",
    "PRODUCT",
    "EVENT",
    "WORK_OF_ART",
    "LAW",
    "NORP",
    "FAC",
    "LOC",
}

_CORP_SUFFIX_RE = re.compile(
    r"\b(inc|incorporated|corp|corporation|llc|ltd|limited|co|company|plc)\.?$",
    re.IGNORECASE,
)


def lexical_normalize_entity(name: str) -> str:
    cleaned = fix_mojibake(name).strip()
    cleaned = re.sub(r"^(the|a|an)\s+", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"('s|s'|’s|s’)$", "", cleaned)
    cleaned = cleaned.strip(" \t\n\r\"'.,:;!?()[]{}-–—@")
    cleaned = _CORP_SUFFIX_RE.sub("", cleaned).strip(" ,.")
    norm = re.sub(r"\s+", " ", cleaned).lower()
    if norm in {"u.s.", "u.s", "us", "usa", "u.s.a.", "u.s.a"}:
        return "united states"
    if norm in {"u.k.", "u.k", "uk"}:
        return "united kingdom"
    return norm


def _clean_surface_entity(name: str) -> str:
    cleaned = fix_mojibake(name).strip()
    cleaned = re.sub(r"^(the)\s+", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"('s|’s)$", "", cleaned)
    cleaned = cleaned.strip(" \t\n\r\"'.,:;!?()[]{}-–—@")
    cleaned = re.sub(r"\s+", " ", cleaned)
    cleaned = re.sub(r"\b(\w+)(\s+\1)+\b", r"\1", cleaned, flags=re.IGNORECASE)
    return cleaned.strip()


def _extract_svo_from_doc(doc) -> list[tuple[str, str, str]]:
    triples: list[tuple[str, str, str]] = []
    ent_by_tok: dict[int, tuple[str, str]] = {}
    for ent in doc.ents:
        if ent.label_ in _ALLOWED_NER:
            surface = _clean_surface_entity(ent.text)
            if len(surface) >= 2:
                for tok in ent:
                    ent_by_tok[tok.i] = (surface, ent.label_)

    def _resolve_arg(tok) -> str | None:
        if tok.i in ent_by_tok:
            return ent_by_tok[tok.i][0]
        if tok.pos_ == "PROPN":
            compound_toks = [c for c in tok.lefts if c.dep_ == "compound" and c.pos_ == "PROPN"]
            phrase = " ".join([c.text for c in compound_toks] + [tok.text])
            cleaned = _clean_surface_entity(phrase)
            if len(cleaned) >= 2:
                return cleaned
        return None

    for tok in doc:
        if tok.pos_ not in {"VERB", "AUX"}:
            continue
        subjs = [c for c in tok.children if c.dep_ in {"nsubj", "nsubjpass"}]
        if not subjs:
            continue
        neg = any(c.dep_ == "neg" for c in tok.children)
        base_pred = f"not_{tok.lemma_.lower()}" if neg else tok.lemma_.lower()

        objs: list[tuple[str, str]] = []
        for child in tok.children:
            if child.dep_ in {"dobj", "obj", "attr", "oprd"}:
                resolved = _resolve_arg(child)
                if resolved:
                    objs.append((base_pred, resolved))
            elif child.dep_ == "prep":
                prep_pred = f"{base_pred}_{child.text.lower()}"
                for pobj in child.children:
                    if pobj.dep_ == "pobj":
                        resolved = _resolve_arg(pobj)
                        if resolved:
                            objs.append((prep_pred, resolved))

        for subj_tok in subjs:
            subj = _resolve_arg(subj_tok)
            if not subj or not subj[0].isalpha():
                continue
            for pred, obj in objs:
                if obj and obj[0].isalpha() and subj.lower() != obj.lower():
                    triples.append((subj, pred, obj))
    return triples


def _is_acronym_of(short: str, full: str) -> bool:
    if not (2 <= len(short) <= 6 and short.isupper() and short.isalpha()):
        return False
    words = [w for w in re.split(r"[\s\-]+", full) if w and w[0].isalpha()]
    if len(words) < len(short):
        return False
    initials = "".join(
        w[0].upper() for w in words if w.lower() not in {"of", "the", "and", "for", "in"}
    )
    if initials == short:
        return True
    all_initials = "".join(w[0].upper() for w in words)
    return all_initials == short


def _compatible_labels(lbl_a: str, lbl_b: str) -> bool:
    if not lbl_a or not lbl_b or lbl_a == "UNKNOWN" or lbl_b == "UNKNOWN":
        return True
    if lbl_a == lbl_b:
        return True
    geo = {"GPE", "LOC", "FAC"}
    if lbl_a in geo and lbl_b in geo:
        return True
    org_prod = {"ORG", "PRODUCT"}
    return lbl_a in org_prod and lbl_b in org_prod


def _share_semantic_cue(a: str, b: str) -> bool:
    ta = set(re.findall(r"[a-z0-9]{3,}", a.lower()))
    tb = set(re.findall(r"[a-z0-9]{3,}", b.lower()))
    if ta & tb:
        return True
    la = a.lower().replace(" ", "")
    lb = b.lower().replace(" ", "")
    if len(la) >= 4 and len(lb) >= 4 and la[:4] == lb[:4]:
        return True
    return False


def build_knowledge_graphs(
    corpus: list[dict],
    facts: list[dict],
    nlp,
    embedder,
    kg_dir: Path,
) -> dict:
    kg_dir.mkdir(parents=True, exist_ok=True)
    fact_texts = [f["text"] for f in facts]
    docs = list(nlp.pipe(fact_texts, batch_size=64))

    raw_mentions_per_fact: list[list[tuple[str, str]]] = []
    raw_triples_per_fact: list[list[tuple[str, str, str]]] = []
    raw_surface_freq: Counter[str] = Counter()
    raw_surface_labels: dict[str, Counter[str]] = defaultdict(Counter)
    article_entities: dict[int, set[str]] = defaultdict(set)

    for fact, doc in zip(facts, docs, strict=True):
        art_id = fact["article_id"]
        fact_ents: list[tuple[str, str]] = []
        seen_in_fact: set[str] = set()
        for ent in doc.ents:
            if ent.label_ not in _ALLOWED_NER:
                continue
            surf = _clean_surface_entity(ent.text)
            if len(surf) < 2:
                continue
            raw_surface_freq[surf] += 1
            raw_surface_labels[surf][ent.label_] += 1
            article_entities[art_id].add(surf)
            if surf not in seen_in_fact:
                fact_ents.append((surf, ent.label_))
                seen_in_fact.add(surf)

        svos = _extract_svo_from_doc(doc)
        for s, _p, o in svos:
            for arg in (s, o):
                if arg not in raw_surface_freq:
                    raw_surface_freq[arg] += 1
                    raw_surface_labels[arg]["UNKNOWN"] += 1
                    article_entities[art_id].add(arg)
                if arg not in seen_in_fact:
                    lbl = raw_surface_labels[arg].most_common(1)[0][0]
                    fact_ents.append((arg, lbl))
                    seen_in_fact.add(arg)

        raw_mentions_per_fact.append(fact_ents)
        raw_triples_per_fact.append(svos)

    raw_kg = _assemble_kg(
        corpus=corpus,
        facts=facts,
        entity_mentions_per_fact=raw_mentions_per_fact,
        triples_per_fact=raw_triples_per_fact,
        entity_labels={k: v.most_common(1)[0][0] for k, v in raw_surface_labels.items()},
        alias_map={},
    )

    lex_groups: dict[str, list[str]] = defaultdict(list)
    for surf in raw_surface_freq:
        key = lexical_normalize_entity(surf)
        if key:
            lex_groups[key].append(surf)

    stage_a_map: dict[str, str] = {}
    stage_a_freq: Counter[str] = Counter()
    stage_a_labels: dict[str, str] = {}
    for _key, variants in lex_groups.items():
        canon = max(variants, key=lambda v: (raw_surface_freq[v], -len(v), v[0].isupper()))
        lbl_counter: Counter[str] = Counter()
        for v in variants:
            stage_a_map[v] = canon
            stage_a_freq[canon] += raw_surface_freq[v]
            lbl_counter.update(raw_surface_labels[v])
        non_unknown = [(lbl, c) for lbl, c in lbl_counter.items() if lbl != "UNKNOWN"]
        stage_a_labels[canon] = (
            max(non_unknown, key=lambda x: x[1])[0] if non_unknown else "UNKNOWN"
        )

    def _is_clean_person_full(name: str) -> bool:
        if stage_a_labels.get(name) != "PERSON":
            return False
        parts = name.split()
        if not (2 <= len(parts) <= 3):
            return False
        if "-" in parts or parts[0].lower() == parts[-1].lower():
            return False
        return all(p[0].isupper() for p in parts if p)

    surname_candidates: dict[str, list[str]] = defaultdict(list)
    for canon in stage_a_freq:
        if _is_clean_person_full(canon):
            surname_candidates[canon.split()[-1].lower()].append(canon)

    article_canons: dict[int, set[str]] = defaultdict(set)
    for art_id, surfs in article_entities.items():
        for s in surfs:
            if s in stage_a_map:
                article_canons[art_id].add(stage_a_map[s])

    stage_b_pair_map: dict[tuple[int, str], str] = {}
    global_alias_votes: dict[str, Counter[str]] = defaultdict(Counter)

    for art_id, canons in article_canons.items():
        canon_list = list(canons)
        for c in canon_list:
            parts = c.split()
            if (
                len(parts) == 1
                and len(c) >= 3
                and c[0].isupper()
                and stage_a_labels.get(c) in {"PERSON", "UNKNOWN"}
            ):
                full_matches = [
                    other
                    for other in canon_list
                    if other != c
                    and _is_clean_person_full(other)
                    and other.split()[-1].lower() == c.lower()
                ]
                if len(full_matches) == 1:
                    stage_b_pair_map[(art_id, c)] = full_matches[0]
                    global_alias_votes[c][full_matches[0]] += 1
            if c.isupper() and 2 <= len(c) <= 6:
                acr_matches = [
                    other for other in canon_list if other != c and _is_acronym_of(c, other)
                ]
                if len(acr_matches) == 1:
                    stage_b_pair_map[(art_id, c)] = acr_matches[0]
                    global_alias_votes[c][acr_matches[0]] += 1

    global_stage_b: dict[str, str] = {}
    for c in stage_a_freq:
        if c in global_alias_votes:
            best_target, count = global_alias_votes[c].most_common(1)[0]
            total_votes = sum(global_alias_votes[c].values())
            if count / total_votes >= 0.75:
                global_stage_b[c] = best_target
        elif (
            len(c.split()) == 1
            and stage_a_labels.get(c) == "PERSON"
            and c.lower() in surname_candidates
        ):
            cands = surname_candidates[c.lower()]
            if len(cands) == 1 and stage_a_freq[cands[0]] >= 2:
                global_stage_b[c] = cands[0]

    stage_b_freq: Counter[str] = Counter()
    for fact, fact_ents in zip(facts, raw_mentions_per_fact, strict=True):
        art_id = fact["article_id"]
        for surf, _ in fact_ents:
            c1 = stage_a_map.get(surf, surf)
            c2 = stage_b_pair_map.get((art_id, c1), global_stage_b.get(c1, c1))
            stage_b_freq[c2] += 1

    unique_b_names = sorted(stage_b_freq.keys())
    parent = {name: name for name in unique_b_names}

    def _find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: str, b: str) -> None:
        ra, rb = _find(a), _find(b)
        if ra == rb:
            return
        keep, drop = (
            (ra, rb) if (stage_b_freq[ra], len(ra)) >= (stage_b_freq[rb], len(rb)) else (rb, ra)
        )
        parent[drop] = keep

    if len(unique_b_names) > 1:
        ent_embs = embedder.encode_texts(unique_b_names)
        n_ent = len(unique_b_names)
        block_size = 512
        for start in range(0, n_ent, block_size):
            end = min(start + block_size, n_ent)
            sims = ent_embs[start:end] @ ent_embs.T
            rows, cols = np.where(sims >= 0.90)
            for r_off, c_idx in zip(rows, cols, strict=True):
                r_idx = start + int(r_off)
                c_idx = int(c_idx)
                if c_idx <= r_idx:
                    continue
                na = unique_b_names[r_idx]
                nb = unique_b_names[c_idx]
                if not _compatible_labels(
                    stage_a_labels.get(na, "UNKNOWN"), stage_a_labels.get(nb, "UNKNOWN")
                ):
                    continue
                if _share_semantic_cue(na, nb):
                    _union(na, nb)

    stage_c_map = {name: _find(name) for name in unique_b_names}
    final_alias_map: dict[str, str] = {}
    for surf in raw_surface_freq:
        c1 = stage_a_map.get(surf, surf)
        c2 = global_stage_b.get(c1, c1)
        final_alias_map[surf] = stage_c_map.get(c2, c2)

    dedup_mentions_per_fact: list[list[tuple[str, str]]] = []
    dedup_triples_per_fact: list[list[tuple[str, str, str]]] = []
    dedup_labels: dict[str, str] = {}

    for fact, fact_ents, svos in zip(
        facts, raw_mentions_per_fact, raw_triples_per_fact, strict=True
    ):
        art_id = fact["article_id"]
        seen_e: set[str] = set()
        d_ents: list[tuple[str, str]] = []
        for surf, lbl in fact_ents:
            c1 = stage_a_map.get(surf, surf)
            c2 = stage_b_pair_map.get((art_id, c1), global_stage_b.get(c1, c1))
            c3 = stage_c_map.get(c2, c2)
            if c3 not in dedup_labels or dedup_labels[c3] == "UNKNOWN":
                dedup_labels[c3] = stage_a_labels.get(c3, lbl)
            if c3 not in seen_e:
                d_ents.append((c3, dedup_labels[c3]))
                seen_e.add(c3)
        dedup_mentions_per_fact.append(d_ents)

        d_svos: list[tuple[str, str, str]] = []
        for s, p, o in svos:
            s1 = stage_a_map.get(s, s)
            s2 = stage_b_pair_map.get((art_id, s1), global_stage_b.get(s1, s1))
            s3 = stage_c_map.get(s2, s2)
            o1 = stage_a_map.get(o, o)
            o2 = stage_b_pair_map.get((art_id, o1), global_stage_b.get(o1, o1))
            o3 = stage_c_map.get(o2, o2)
            if s3.lower() != o3.lower():
                d_svos.append((s3, p, o3))
        dedup_triples_per_fact.append(d_svos)

    dedup_kg = _assemble_kg(
        corpus=corpus,
        facts=facts,
        entity_mentions_per_fact=dedup_mentions_per_fact,
        triples_per_fact=dedup_triples_per_fact,
        entity_labels=dedup_labels,
        alias_map=final_alias_map,
    )

    communities = _build_communities(dedup_kg, facts)

    raw_corpus_tokens = sum(count_tokens(a.get("body", "")) for a in corpus)
    nlp_processed_tokens = sum(f["raw_token_count"] for f in facts)
    raw_ser_tokens = _compute_kg_serialization_tokens(raw_kg)
    dedup_ser_tokens = _compute_kg_serialization_tokens(dedup_kg)
    comm_tokens = sum(c["token_count"] for c in communities)

    raw_e_cnt = len(raw_kg["entities"])
    dedup_e_cnt = len(dedup_kg["entities"])
    ent_reduction = ((raw_e_cnt - dedup_e_cnt) / raw_e_cnt * 100.0) if raw_e_cnt > 0 else 0.0
    tok_savings = (
        ((raw_ser_tokens - dedup_ser_tokens) / raw_ser_tokens * 100.0)
        if raw_ser_tokens > 0
        else 0.0
    )

    stats = {
        "articles_count": len(corpus),
        "facts_count": len(facts),
        "raw_corpus_tokens": int(raw_corpus_tokens),
        "nlp_processed_tokens": int(nlp_processed_tokens),
        "llm_indexing_tokens": 0,
        "raw_entities_count": int(raw_e_cnt),
        "dedup_entities_count": int(dedup_e_cnt),
        "entity_reduction_pct": float(round(ent_reduction, 2)),
        "raw_svo_triples_count": int(raw_kg["svo_count"]),
        "dedup_svo_triples_count": int(dedup_kg["svo_count"]),
        "cooccurrence_edges_count": int(dedup_kg["cooccur_count"]),
        "total_nodes": int(dedup_kg["graph"].number_of_nodes()),
        "total_edges": int(dedup_kg["graph"].number_of_edges()),
        "raw_kg_serialization_tokens": int(raw_ser_tokens),
        "dedup_kg_serialization_tokens": int(dedup_ser_tokens),
        "kg_token_savings_pct": float(round(tok_savings, 2)),
        "communities_count": len(communities),
        "community_summary_tokens": int(comm_tokens),
    }

    with (kg_dir / "raw_kg.pkl").open("wb") as f:
        pickle.dump(raw_kg, f)
    with (kg_dir / "dedup_kg.pkl").open("wb") as f:
        pickle.dump(dedup_kg, f)
    (kg_dir / "communities.json").write_text(
        json.dumps(communities, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (kg_dir / "kg_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (kg_dir / "alias_map.json").write_text(
        json.dumps(final_alias_map, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return stats


def _assemble_kg(
    corpus: list[dict],
    facts: list[dict],
    entity_mentions_per_fact: list[list[tuple[str, str]]],
    triples_per_fact: list[list[tuple[str, str, str]]],
    entity_labels: dict[str, str],
    alias_map: dict[str, str],
) -> dict:
    g = nx.Graph()
    entity_freq: Counter[str] = Counter()
    for ents in entity_mentions_per_fact:
        for name, _ in ents:
            entity_freq[name] += 1

    entity_names = sorted(entity_freq.keys())
    entity_to_id = {name: idx for idx, name in enumerate(entity_names)}

    for name, eid in entity_to_id.items():
        g.add_node(
            f"E:{eid}",
            node_type="entity",
            name=name,
            label=entity_labels.get(name, "UNKNOWN"),
            freq=int(entity_freq[name]),
        )

    for article in corpus:
        aid = article["article_id"]
        a_node = f"A:{aid}"
        g.add_node(
            a_node,
            node_type="article",
            title=article["title"],
            source=article["source"],
            published_date=article["published_date"],
            url=article["url"],
        )
        if article["source"]:
            s_node = f"S:{article['source']}"
            if s_node not in g:
                g.add_node(s_node, node_type="source", name=article["source"])
            g.add_edge(a_node, s_node, rel_type="PUBLISHED_BY", weight=0.8)
        if article["published_date"]:
            d_node = f"D:{article['published_date']}"
            if d_node not in g:
                g.add_node(d_node, node_type="date", name=article["published_date"])
            g.add_edge(a_node, d_node, rel_type="PUBLISHED_ON", weight=0.8)
        if article["author"]:
            w_node = f"W:{article['author']}"
            if w_node not in g:
                g.add_node(w_node, node_type="author", name=article["author"])
            g.add_edge(a_node, w_node, rel_type="WRITTEN_BY", weight=0.4)

    svo_triples_unique: set[tuple[str, str, str]] = set()
    svo_edges: dict[tuple[str, str], dict] = {}
    cooccur_count = 0

    for fact, ents, svos in zip(facts, entity_mentions_per_fact, triples_per_fact, strict=True):
        fid = fact["fact_id"]
        f_node = f"F:{fid}"
        a_node = f"A:{fact['article_id']}"
        g.add_node(f_node, node_type="fact", fact_id=fid, article_id=fact["article_id"])
        g.add_edge(f_node, a_node, rel_type="FROM_ARTICLE", weight=0.5)

        e_ids: list[int] = []
        for name, _ in ents:
            eid = entity_to_id[name]
            e_ids.append(eid)
            g.add_edge(f_node, f"E:{eid}", rel_type="MENTIONS", weight=1.0)

        for i in range(len(e_ids)):
            for j in range(i + 1, len(e_ids)):
                u, v = f"E:{e_ids[i]}", f"E:{e_ids[j]}"
                if g.has_edge(u, v):
                    g[u][v]["weight"] += 0.5
                else:
                    g.add_edge(u, v, rel_type="CO_OCCURS", weight=1.0)
                    cooccur_count += 1

        for s, p, o in svos:
            if s not in entity_to_id or o not in entity_to_id:
                continue
            svo_triples_unique.add((s, p, o))
            u, v = f"E:{entity_to_id[s]}", f"E:{entity_to_id[o]}"
            if u == v:
                continue
            key = (u, v) if u < v else (v, u)
            if key not in svo_edges:
                svo_edges[key] = {"predicates": [p], "fact_ids": [fid]}
            else:
                if p not in svo_edges[key]["predicates"]:
                    svo_edges[key]["predicates"].append(p)
                svo_edges[key]["fact_ids"].append(fid)
            if g.has_edge(u, v):
                g[u][v]["weight"] += 1.5
                g[u][v]["rel_type"] = "SVO_RELATION"
                g[u][v]["predicates"] = svo_edges[key]["predicates"]
                g[u][v]["fact_ids"] = svo_edges[key]["fact_ids"]
            else:
                g.add_edge(
                    u,
                    v,
                    rel_type="SVO_RELATION",
                    weight=1.5,
                    predicates=svo_edges[key]["predicates"],
                    fact_ids=svo_edges[key]["fact_ids"],
                )

    entities_list = [
        {
            "entity_id": eid,
            "name": name,
            "label": entity_labels.get(name, "UNKNOWN"),
            "freq": int(entity_freq[name]),
        }
        for name, eid in entity_to_id.items()
    ]

    return {
        "graph": g,
        "entities": entities_list,
        "entity_to_id": entity_to_id,
        "svo_triples": sorted(svo_triples_unique),
        "svo_count": len(svo_triples_unique),
        "cooccur_count": cooccur_count,
        "alias_map": alias_map,
    }


def _compute_kg_serialization_tokens(kg_data: dict) -> int:
    entity_lines = [e["name"] for e in kg_data["entities"]]
    triple_lines = [f"{s} | {p} | {o}" for s, p, o in kg_data["svo_triples"]]
    text = "\n".join(entity_lines + triple_lines)
    return count_tokens(text)


def _build_communities(dedup_kg: dict, facts: list[dict]) -> list[dict]:
    g: nx.Graph = dedup_kg["graph"]
    entity_nodes = [n for n, d in g.nodes(data=True) if d.get("node_type") == "entity"]
    entity_sub = g.subgraph(entity_nodes).copy()
    if entity_sub.number_of_nodes() == 0:
        return []

    raw_comms = list(nx.community.louvain_communities(entity_sub, weight="weight", seed=42))
    raw_comms.sort(key=len, reverse=True)

    fact_map = {f["fact_id"]: f for f in facts}
    communities: list[dict] = []
    cid = 0

    for comm_nodes in raw_comms:
        if len(comm_nodes) < 3:
            continue
        sub = entity_sub.subgraph(comm_nodes)
        pr = (
            nx.pagerank(sub, weight="weight")
            if sub.number_of_edges() > 0
            else {n: 1.0 for n in comm_nodes}
        )
        ranked_nodes = sorted(comm_nodes, key=lambda n: pr.get(n, 0.0), reverse=True)
        top_entities = [g.nodes[n]["name"] for n in ranked_nodes[:8]]
        top_entity_ids = [int(n.split(":")[1]) for n in ranked_nodes]

        rel_snippets: list[str] = []
        for u, v, data in sub.edges(data=True):
            if data.get("rel_type") == "SVO_RELATION" and data.get("predicates"):
                rel_snippets.append(
                    f"{g.nodes[u]['name']} {data['predicates'][0]} {g.nodes[v]['name']}"
                )
            if len(rel_snippets) >= 4:
                break

        fact_scores: Counter[int] = Counter()
        for n in ranked_nodes[:12]:
            for nbr in g.neighbors(n):
                if nbr.startswith("F:"):
                    fid = int(nbr.split(":")[1])
                    fact_scores[fid] += 1

        top_fact_ids = [fid for fid, _ in fact_scores.most_common(3)]
        top_fact_texts = [fact_map[fid]["text"] for fid in top_fact_ids if fid in fact_map]

        parts = [f"[Community {cid}] Entities: {', '.join(top_entities)}."]
        if rel_snippets:
            parts.append(f"Relations: {'; '.join(rel_snippets)}.")
        if top_fact_texts:
            parts.append("Evidence: " + " ".join(top_fact_texts[:2]))
        summary_text = " ".join(parts)

        communities.append(
            {
                "community_id": cid,
                "size": len(comm_nodes),
                "top_entities": top_entities,
                "entity_ids": top_entity_ids,
                "fact_ids": [fid for fid, _ in fact_scores.most_common(15)],
                "summary": summary_text,
                "token_count": count_tokens(summary_text),
            }
        )
        cid += 1
    return communities


def load_kg_artifacts(kg_dir: Path) -> tuple[dict, dict, list[dict], dict]:
    with (kg_dir / "raw_kg.pkl").open("rb") as f:
        raw_kg = pickle.load(f)
    with (kg_dir / "dedup_kg.pkl").open("rb") as f:
        dedup_kg = pickle.load(f)
    communities = json.loads((kg_dir / "communities.json").read_text(encoding="utf-8"))
    stats = json.loads((kg_dir / "kg_stats.json").read_text(encoding="utf-8"))
    return raw_kg, dedup_kg, communities, stats
