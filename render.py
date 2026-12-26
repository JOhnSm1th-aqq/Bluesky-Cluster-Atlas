import argparse
import json
import os
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter
import numpy as np
from matplotlib.lines import Line2D

LANG_NAMES = {
    "de": "German", "ja": "Japanese", "es": "Spanish", "fr": "French",
    "ko": "Korean", "pt": "Portuguese", "fi": "Finnish", "nl": "Dutch",
    "it": "Italian", "pl": "Polish", "ru": "Russian", "sv": "Swedish",
    "tr": "Turkish", "zh": "Chinese", "uk": "Ukrainian", "da": "Danish",
    "no": "Norwegian", "cs": "Czech", "ca": "Catalan", "th": "Thai",
    "id": "Indonesian", "vi": "Vietnamese", "ar": "Arabic", "he": "Hebrew",
    "el": "Greek", "en": "English",
}

# Neon palette for lifted non-English communities
NEON_PALETTE = [
    "#00e5ff",  # cyan
    "#ff4fd8",  # magenta
    "#ffe600",  # yellow
    "#80ff00",  # lime
    "#ff5252",  # coral red
    "#00ffc8",  # mint/teal
    "#b388ff",  # violet
    "#ff9e40",  # orange
]

GROUND_COLOR = "#8f9cb3"  # muted slate gray for English/mixed communities


def load_community_info(lang_path: str, n_comms: int, threshold: float = 0.75):
    lifted = {}
    if not os.path.exists(lang_path):
        print(f"Warning: {lang_path} not found. Rendering without language labels.")
        return lifted

    with open(lang_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    for cid in range(n_comms):
        entry = data.get(str(cid), {})
        shares = entry.get("langs", {})
        if not shares:
            continue
        non_en = {k: v for k, v in shares.items() if k != "en"}
        if not non_en:
            continue
        top_lang, top_share = max(non_en.items(), key=lambda item: item[1])
        if top_share >= threshold:
            name = LANG_NAMES.get(top_lang, top_lang.upper())
            lifted[cid] = (name, top_share)
    return lifted


def normalize_coords(coords: np.ndarray) -> np.ndarray:
    c = coords.astype(np.float32).copy()
    c -= c.mean(axis=0, keepdims=True)
    scale = np.max(np.abs(c)) or 1.0
    c /= scale * 1.15
    return c


def draw_ground_grid(ax, lim=1.35, n_lines=9):
    vals = np.linspace(-lim, lim, n_lines)
    for v in vals:
        ax.plot([v, v], [-lim, lim], [0, 0], color="#1c212b", linewidth=0.6, alpha=0.85, zorder=0)
        ax.plot([-lim, lim], [v, v], [0, 0], color="#1c212b", linewidth=0.6, alpha=0.85, zorder=0)


def setup_figure(figsize=(8, 8), dpi=150):
    fig = plt.figure(figsize=figsize, dpi=dpi, facecolor="#000000")
    ax = fig.add_subplot(111, projection="3d", facecolor="#000000")
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    ax.set_axis_off()
    return fig, ax


def draw_frame(
    fig,
    ax,
    coords2d,
    z_vals,
    membership,
    edges,
    order_norm,
    lifted,
    lifted_colors,
    elev=24.0,
    azim=45.0,
    reveal=1.0,
    lift_factor=1.0,
    max_edges=6000,
    show_labels=False,
):
    ax.clear()
    ax.set_facecolor("#000000")
    ax.set_axis_off()
    fig.subplots_adjust(left=0.0, right=0.82, top=1.0, bottom=0.0)

    draw_ground_grid(ax, lim=1.35, n_lines=9)

    visible = order_norm <= reveal
    z_cur = z_vals * lift_factor

    # Subtle edges (drawn lightly so dots stay crisp)
    if reveal > 0.05 and len(edges) > 0:
        e = edges[:min(len(edges), max_edges)]
        mask = visible[e[:, 0]] & visible[e[:, 1]]
        e_vis = e[mask]
        if len(e_vis) > 0:
            xs = coords2d[e_vis, 0]
            ys = coords2d[e_vis, 1]
            zs = z_cur[e_vis]
            for i in range(len(e_vis)):
                ax.plot(
                    [xs[i, 0], xs[i, 1]],
                    [ys[i, 0], ys[i, 1]],
                    [zs[i, 0], zs[i, 1]],
                    color="#6b778d",
                    alpha=0.05,
                    linewidth=0.35,
                )

    # 1. Ground (English / mixed) nodes in muted slate gray
    lifted_cids = set(lifted.keys())
    is_lifted = np.isin(membership, list(lifted_cids))
    ground_idx = np.where(visible & (~is_lifted))[0]
    if len(ground_idx) > 0:
        ax.scatter(
            coords2d[ground_idx, 0],
            coords2d[ground_idx, 1],
            z_cur[ground_idx],
            c=GROUND_COLOR,
            s=9,
            alpha=0.72,
            edgecolors="none",
            depthshade=True,
        )

    # Sort lifted communities by size (largest first)
    sorted_lifted = sorted(
        lifted.items(),
        key=lambda item: int((membership == item[0]).sum()),
        reverse=True,
    )

    legend_handles = []

    # 2. Lifted non-English nodes in neon colors + vertical dashed drop-lines
    for rank, (cid, (lang_name, share)) in enumerate(sorted_lifted):
        idxs = np.where(visible & (membership == cid))[0]
        if len(idxs) == 0:
            continue
        color = lifted_colors[cid]
        label_text = f"{lang_name} ({share*100:.0f}%)"

        # Soft outer glow pass
        ax.scatter(
            coords2d[idxs, 0],
            coords2d[idxs, 1],
            z_cur[idxs],
            c=color,
            s=26,
            alpha=0.14,
            edgecolors="none",
            depthshade=False,
        )
        # Crisp inner dot pass
        ax.scatter(
            coords2d[idxs, 0],
            coords2d[idxs, 1],
            z_cur[idxs],
            c=color,
            s=10,
            alpha=0.95,
            edgecolors="none",
            depthshade=False,
        )

        # Dashed drop-line from centroid to ground grid
        if lift_factor > 0.05:
            cx = float(coords2d[idxs, 0].mean())
            cy = float(coords2d[idxs, 1].mean())
            cz = float(z_cur[idxs].mean())
            ax.plot(
                [cx, cx], [cy, cy], [0.0, cz],
                color=color,
                linestyle=(0, (4, 4)),
                linewidth=1.0,
                alpha=0.75 * lift_factor,
            )
            ax.scatter([cx], [cy], [0.0], c=color, s=16, alpha=0.85 * lift_factor, edgecolors="none")

            if show_labels and lift_factor > 0.6:
                if rank < 3:
                    # Top 3 largest: floating 3D label above the cluster
                    ax.text(
                        cx, cy, cz + 0.05,
                        label_text,
                        color=color,
                        fontsize=8.5,
                        fontweight="bold",
                        ha="center",
                        va="bottom",
                    )
                else:
                    # All smaller clusters: collect for the side legend
                    legend_handles.append(
                        Line2D(
                            [0], [0],
                            marker="o",
                            color="none",
                            label=label_text,
                            markerfacecolor=color,
                            markersize=7,
                        )
                    )

    ax.set_xlim(-1.85, 1.85)
    ax.set_ylim(-1.85, 1.85)
    ax.set_zlim(-0.05, 2.2)
    ax.view_init(elev=elev, azim=azim)

    # Clear previous HUD text overlays and legends before redrawing
    for txt in list(fig.texts):
        txt.remove()
    for leg in list(fig.legends):
        leg.remove()

    fig.text(
        0.41, 0.94,
        "Live Bluesky data: who interacts with who",
        color="#f1f5f9",
        fontsize=13,
        fontweight="bold",
        ha="center",
        va="top",
    )
    n_visible = int(visible.sum())
    fig.text(
        0.04, 0.075,
        f"accounts: {n_visible:,}",
        color="#f1f5f9",
        fontsize=11,
        fontweight="bold",
        ha="left",
        va="bottom",
    )
    fig.text(
        0.04, 0.042,
        "1 dot = 1 account · line = like / reply",
        color="#cbd5e1",
        fontsize=8.5,
        ha="left",
        va="bottom",
    )

    if show_labels and legend_handles:
        leg = fig.legend(
            handles=legend_handles,
            loc="center right",
            bbox_to_anchor=(0.98, 0.5),
            frameon=False,
            labelcolor="white",
            fontsize=8.5,
            handletextpad=0.6,
            borderpad=0.5,
            title="Other Languages",
            title_fontsize=9,
        )
        leg.get_title().set_color("#94a3b8")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--graph", default="data/graph.npz")
    parser.add_argument("--langs", default="data/languages.json")
    parser.add_argument("--out-dir", default="output")
    parser.add_argument("--still", type=float, default=None, help="Save one PNG at this angle factor")
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--threshold", type=float, default=0.75, help="Min non-English share to lift")
    parser.add_argument("--frames", type=int, default=120)
    parser.add_argument("--labels", action="store_true", help="Show language name labels above lifted clusters")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    g = np.load(args.graph, allow_pickle=True)
    coords2d = normalize_coords(g["pos"])
    membership = g["memb"]
    edges = g["edges"]
    order = g["first_seen"].astype(np.float64)

    order_norm = (order - order.min()) / (order.max() - order.min() + 1e-9)
    n_comms = int(membership.max() + 1)
    lifted = load_community_info(args.langs, n_comms, threshold=args.threshold)

    # Assign neon colors in order to lifted communities
    lifted_colors = {
        cid: NEON_PALETTE[i % len(NEON_PALETTE)]
        for i, cid in enumerate(sorted(lifted.keys()))
    }

    # Stagger lift heights cleanly so clusters float at different levels
    z_vals = np.zeros(len(membership), dtype=np.float32)
    for i, cid in enumerate(sorted(lifted.keys())):
        _, share = lifted[cid]
        z_vals[membership == cid] = 0.40 + 0.14 * i

    print(f"Loaded {len(membership):,} accounts, {n_comms} communities")
    print(f"Lifting {len(lifted)} non-English communities (>= {args.threshold*100:.0f}% share):")
    for cid, (name, share) in lifted.items():
        print(f"  Community {cid:2d}: {name} ({share*100:.1f}%) -> {lifted_colors[cid]}")

    fig, ax = setup_figure()
    png_path = os.path.join(args.out_dir, "network.png")
    azim = 35.0 if args.still is None else (args.still * 25.0) % 360

    draw_frame(
        fig, ax, coords2d, z_vals, membership, edges, order_norm,
        lifted, lifted_colors,
        elev=24.0, azim=azim, reveal=1.0, lift_factor=1.0,
        show_labels=args.labels,
    )
    fig.savefig(png_path, facecolor="#000000", dpi=150)
    print(f"Saved {png_path}")

    if args.still is not None or args.no_video:
        plt.close(fig)
        return

    mp4_path = os.path.join(args.out_dir, "network.mp4")
    print(f"Rendering {args.frames} frames to {mp4_path}...")

    def update(frame):
        t = frame / max(args.frames - 1, 1)
        reveal = min(1.0, t / 0.35)
        lift = float(np.clip((t - 0.30) / 0.30, 0.0, 1.0))
        elev = 85.0 - 61.0 * lift
        azim = 20.0 + 180.0 * t
        draw_frame(
            fig, ax, coords2d, z_vals, membership, edges, order_norm,
            lifted, lifted_colors,
            elev=elev, azim=azim, reveal=reveal, lift_factor=lift,
            show_labels=args.labels,
        )

    anim = FuncAnimation(fig, update, frames=args.frames, interval=50)
    try:
        writer = FFMpegWriter(fps=24, bitrate=2400)
        anim.save(mp4_path, writer=writer, savefig_kwargs={"facecolor": "#000000"})
        print(f"Saved {mp4_path}")
    except Exception as e:
        print(f"Could not save MP4 (is ffmpeg installed?): {e}")
    plt.close(fig)


if __name__ == "__main__":
    main()