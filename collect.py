"""Listen to Bluesky Jetstream (public, no account) and record who interacts with whom.

An interaction is a like, repost or reply from one account to another (follows optional).
Writes data/edges.tsv.gz (source, target, kind) and data/collect_meta.json.
Read-only: it never posts, likes, follows or logs in.
"""
import argparse, asyncio, gzip, json, os, time
import websockets

COLLECTIONS = ["app.bsky.feed.like", "app.bsky.feed.repost", "app.bsky.feed.post", "app.bsky.graph.follow"]
URL = "wss://jetstream2.us-west.bsky.network/subscribe?" + "&".join("wantedCollections=" + c for c in COLLECTIONS)


def did_of(uri):
    return uri.split("/")[2] if uri and uri.startswith("at://") else None


async def run(seconds, out, follows):
    os.makedirs(out, exist_ok=True)
    counts, t0, last = {}, time.time(), 0
    with gzip.open(os.path.join(out, "edges.tsv.gz"), "wt") as edges:
        while time.time() - t0 < seconds:
            url = URL + (f"&cursor={last}" if last else "")   # resume where we stopped
            try:
                async with websockets.connect(url, ping_interval=30, ping_timeout=30, max_size=None) as ws:
                    while time.time() - t0 < seconds:
                        msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=30))
                        if msg["time_us"] <= last:
                            continue
                        last = msg["time_us"]
                        c = msg.get("commit")
                        if msg.get("kind") != "commit" or c["operation"] != "create":
                            continue
                        kind, rec, src, dst = c["collection"].split(".")[-1], c["record"], msg["did"], None
                        if kind in ("like", "repost"):
                            dst = did_of(rec.get("subject", {}).get("uri"))
                        elif kind == "follow":
                            dst = rec.get("subject") if follows else None
                        elif kind == "post" and rec.get("reply"):
                            kind, dst = "reply", did_of(rec["reply"]["parent"]["uri"])
                        counts[kind] = counts.get(kind, 0) + 1
                        if dst and dst != src and kind != "post":
                            edges.write(f"{src}\t{dst}\t{kind}\n")
            except (asyncio.TimeoutError, OSError, websockets.WebSocketException) as e:
                print(f"connection problem ({type(e).__name__}), reconnecting...")
                await asyncio.sleep(5)
    meta = {"seconds": round(time.time() - t0), "counts": counts, "collected_utc": time.strftime("%Y-%m-%d %H:%M", time.gmtime(t0))}
    json.dump(meta, open(os.path.join(out, "collect_meta.json"), "w"), indent=1)
    print(meta)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--minutes", type=float, default=12, help="how long to listen (default 12)")
    ap.add_argument("--out", default="data", help="output folder (default ./data)")
    ap.add_argument("--follows", action="store_true", help="also count follows as interactions")
    a = ap.parse_args()
    asyncio.run(run(a.minutes * 60, a.out, a.follows))