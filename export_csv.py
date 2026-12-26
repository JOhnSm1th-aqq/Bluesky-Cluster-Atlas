"""Append timestamped summary rows from the latest pipeline run for Power BI.

Reads:  data/collect_meta.json, data/graph.npz, data/languages.json
Writes: history/snapshots.csv, history/communities.csv (appends, never overwrites)
"""
import argparse
import csv
import json
import os
import numpy as np

LANG_NAMES = {
    "de": "German", "ja": "Japanese", "es": "Spanish", "fr": "French",
    "ko": "Korean", "pt": "Portuguese", "fi": "Finnish", "nl": "Dutch",
    "it": "Italian", "pl": "Polish", "ru": "Russian", "sv": "Swedish",
    "tr": "Turkish", "zh": "Chinese", "uk": "Ukrainian", "da": "Danish",
    "no": "Norwegian", "cs": "Czech", "ca": "Catalan", "th": "Thai",
    "id": "Indonesian", "vi": "Vietnamese", "ar": "Arabic", "he": "Hebrew",
    "el": "Greek", "en": "English",
}


def append_rows(path, fieldnames, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    file_exists = os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", default="data", help="folder with collect_meta.json, graph.npz, languages.json")
    ap.add_argument("--out", default="history", help="folder to store timestamped CSVs")
    a = ap.parse_args()

    with open(os.path.join(a.data, "collect_meta.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)

    g = np.load(os.path.join(a.data, "graph.npz"))
    memb = g["memb"]
    edges = g["edges"]

    with open(os.path.join(a.data, "languages.json"), "r", encoding="utf-8") as f:
        langs = json.load(f)

    captured_at = meta["collected_utc"]
    counts = meta.get("counts", {})
    n_accounts = int(len(memb))
    n_edges = int(len(edges))
    n_communities = int(memb.max()) + 1

    # 1. Snapshot summary (1 row per run)
    snapshot_fields = [
        "captured_at", "duration_sec", "likes", "reposts", "replies", "follows", "posts",
        "total_events", "core_accounts", "core_links", "num_communities",
    ]
    snapshot_row = {
        "captured_at": captured_at,
        "duration_sec": meta.get("seconds", 0),
        "likes": counts.get("like", 0),
        "reposts": counts.get("repost", 0),
        "replies": counts.get("reply", 0),
        "follows": counts.get("follow", 0),
        "posts": counts.get("post", 0),
        "total_events": sum(counts.values()),
        "core_accounts": n_accounts,
        "core_links": n_edges,
        "num_communities": n_communities,
    }
    append_rows(os.path.join(a.out, "snapshots.csv"), snapshot_fields, [snapshot_row])

    # 2. Community breakdown (1 row per community sampled in languages.json)
    comm_fields = [
        "captured_at", "community_id", "account_count", "accounts_sampled",
        "top_lang_code", "top_lang_name", "top_lang_share", "is_non_english",
    ]
    comm_rows = []
    for cid_str, info in langs.items():
        shares = info.get("langs", {})
        if shares:
            top_code, top_share = max(shares.items(), key=lambda x: x[1])
            top_name = LANG_NAMES.get(top_code, top_code.upper())
            is_non_en = 1 if top_code != "en" else 0
        else:
            top_code, top_name, top_share, is_non_en = "unk", "Unknown", 0.0, 0

        comm_rows.append({
            "captured_at": captured_at,
            "community_id": int(cid_str),
            "account_count": info.get("size", 0),
            "accounts_sampled": info.get("accounts_sampled", 0),
            "top_lang_code": top_code,
            "top_lang_name": top_name,
            "top_lang_share": top_share,
            "is_non_english": is_non_en,
        })

    append_rows(os.path.join(a.out, "communities.csv"), comm_fields, comm_rows)
    print(f"Appended 1 snapshot and {len(comm_rows)} community rows for {captured_at} into {a.out}/")


if __name__ == "__main__":
    main()