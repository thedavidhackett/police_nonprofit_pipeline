"""
Reusable radial hub-and-spoke chart function.

Given an organization name and a {donor_name: amount} dict, draws a
radial chart with:
  - one spoke per donor, line width scaled to amount (log scale by default)
  - only the top N donors labeled (rounded boxes), rest shown as small dots
  - donor positions around the circle shuffled (not sorted by size) so
    labeled/unlabeled nodes are interspersed
  - unlabeled donors given shorter spokes to free up outer space for labels
  - collision avoidance so labels never overlap (with thin connector
    lines when a label had to be nudged)

Usage:
    from radial_donor_chart import make_radial_donor_chart

    make_radial_donor_chart(
        org_name="Your Organization",
        data={"Nonprofit A": 12000, "Nonprofit B": 500, ...},
        output_folder="/mnt/user-data/outputs",
    )
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


def make_radial_donor_chart(
    org_name: str,
    data: dict,
    output_folder: str,
    filename: str = None,
    label_top_n: int = 20,
    use_log_scale: bool = True,
    unlabeled_radius_fraction: float = 0.55,
    min_label_gap_deg: float = 6.0,
    seed: int = 0,
    figsize: tuple = (20, 20),
    dpi: int = 200,
    subtitle: str = None,
):
    """
    Build and save a radial hub-and-spoke donor chart.

    Parameters
    ----------
    org_name : str
        Name of the central hub organization (shown at center and as title).
    data : dict
        Mapping of {donor_name: amount_donated}. Amounts should be numeric.
    output_folder : str
        Directory to save the output PNG into. Created if it doesn't exist.
    filename : str, optional
        Output filename (without folder). Defaults to a slugified org_name.
    label_top_n : int
        Number of highest-donating nodes to label. Rest are shown as
        small unlabeled dots.
    use_log_scale : bool
        If True, line width / dot size are scaled on log10(amount) --
        recommended when donations are highly skewed.
    unlabeled_radius_fraction : float
        Fraction of full radius used for unlabeled node spokes (0-1).
        Lower = tighter inner ring = more room for outer labels.
    min_label_gap_deg : float
        Minimum angular separation enforced between adjacent labels.
    seed : int
        Random seed controlling the shuffle of unlabeled node positions
        in the gaps between top-N donors. Change for a different arrangement.
    figsize : tuple
        Matplotlib figure size in inches.
    dpi : int
        Output resolution.
    subtitle : str, optional
        Text shown under the title. Defaults to an auto-generated summary.

    Returns
    -------
    str
        Full path to the saved PNG file.
    """
    rng = np.random.default_rng(seed)

    names = list(data.keys())
    vals = np.array(list(data.values()), dtype=float)
    n = len(names)

    if n == 0:
        raise ValueError("data must contain at least one donor.")
    label_top_n = min(label_top_n, n)

    # -------------------------------------------------------------
    # Place top N donors at evenly-spaced slots around the circle;
    # unlabeled donors fill the gaps in random order.
    # -------------------------------------------------------------
    top_n_orig = list(np.argsort(-vals)[:label_top_n])
    top_n_orig_set = set(top_n_orig)
    other_orig = [i for i in range(n) if i not in top_n_orig_set]

    # linspace(0, n, label_top_n, endpoint=False) gives steps of n/label_top_n,
    # guaranteed unique after rounding since n >= label_top_n.
    top_slots = [int(round(x)) % n for x in np.linspace(0, n, label_top_n, endpoint=False)]
    other_slots = [i for i in range(n) if i not in set(top_slots)]

    rng.shuffle(other_orig)

    position_order = np.empty(n, dtype=int)
    for slot, orig_idx in zip(top_slots, top_n_orig):
        position_order[slot] = orig_idx
    for slot, orig_idx in zip(other_slots, other_orig):
        position_order[slot] = orig_idx

    names = [names[i] for i in position_order]
    vals = vals[position_order]

    top_n_idx_sorted = list(np.argsort(-vals)[:label_top_n])
    top_n_idx = set(top_n_idx_sorted)

    # -------------------------------------------------------------
    # Layout: even angular spacing, shortened radius for unlabeled nodes
    # -------------------------------------------------------------
    radius = 10.0
    angles_deg = np.linspace(90, 90 + 360, n, endpoint=False)
    angles = np.deg2rad(angles_deg)

    node_radius = np.where(
        np.isin(np.arange(n), list(top_n_idx)),
        radius,
        radius * unlabeled_radius_fraction,
    )
    xs = node_radius * np.cos(angles)
    ys = node_radius * np.sin(angles)

    # -------------------------------------------------------------
    # Collision avoidance: nudge label angles apart (top-N only)
    # -------------------------------------------------------------
    def relax(angles_list, min_gap, iterations=200):
        a = np.array(angles_list, dtype=float)
        n_ = len(a)
        if n_ < 2:
            return a
        for _ in range(iterations):
            moved = False
            order_idx = np.argsort(a)
            a_sorted = a[order_idx]
            for k in range(n_):
                j = (k + 1) % n_
                gap = (a_sorted[j] - a_sorted[k]) % 360
                if j == 0:
                    gap = (360 - a_sorted[-1] + a_sorted[0]) % 360
                if 0 < gap < min_gap:
                    deficit = (min_gap - gap) / 2
                    a_sorted[k] = (a_sorted[k] - deficit) % 360
                    a_sorted[j] = (a_sorted[j] + deficit) % 360
                    moved = True
            a[order_idx] = a_sorted
            if not moved:
                break
        return a

    label_angles = sorted(angles_deg[i] for i in top_n_idx_sorted)
    adjusted = relax(label_angles, min_label_gap_deg)
    angle_to_adjusted = dict(zip(label_angles, adjusted))
    label_angle_for_idx = {i: angle_to_adjusted[angles_deg[i]] for i in top_n_idx_sorted}

    # -------------------------------------------------------------
    # Scales: value -> line width / dot size
    # -------------------------------------------------------------
    def scale(v, in_min, in_max, out_min, out_max):
        if in_max == in_min:
            return np.full_like(v, (out_min + out_max) / 2)
        return out_min + (v - in_min) / (in_max - in_min) * (out_max - out_min)

    transformed = np.log10(np.clip(vals, 1e-9, None)) if use_log_scale else vals
    lw = scale(transformed, transformed.min(), transformed.max(), 0.2, 6.0)
    dot = scale(transformed, transformed.min(), transformed.max(), 5, 220)

    # -------------------------------------------------------------
    # Plot
    # -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=figsize)
    lim = radius * 1.9
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.axis("off")
    ax.set_aspect("equal")

    for i, (x, y, w) in enumerate(zip(xs, ys, lw)):
        is_top = i in top_n_idx
        ax.plot(
            [0, x], [0, y],
            color="black",
            linewidth=w,
            alpha=0.9 if is_top else 0.35,
            solid_capstyle="round",
            zorder=2 if is_top else 1,
        )

    unlabeled_mask = np.array([i not in top_n_idx for i in range(n)])
    labeled_mask = ~unlabeled_mask

    ax.scatter(xs[unlabeled_mask], ys[unlabeled_mask], s=dot[unlabeled_mask],
               color="black", alpha=0.4, zorder=2)
    ax.scatter(xs[labeled_mask], ys[labeled_mask], s=dot[labeled_mask],
               color="black", zorder=3)

    label_radius_factor = 1.12
    connector_radius_factor = 1.05
    for i, (ang_deg, label, x, y) in enumerate(zip(angles_deg, names, xs, ys)):
        if i not in top_n_idx:
            continue
        adj_ang = label_angle_for_idx[i]
        adj_rad = np.deg2rad(adj_ang)
        lx = radius * label_radius_factor * np.cos(adj_rad)
        ly = radius * label_radius_factor * np.sin(adj_rad)

        if abs((adj_ang - ang_deg + 180) % 360 - 180) > 0.5:
            cx = radius * connector_radius_factor * np.cos(adj_rad)
            cy = radius * connector_radius_factor * np.sin(adj_rad)
            ax.plot([x, cx], [y, cy], color="gray", linewidth=0.6, zorder=3)

        ha = "left" if lx >= 0 else "right"
        ax.text(
            lx, ly, label,
            ha=ha, va="center", fontsize=13,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="black", lw=1.0),
            zorder=4,
        )

    # -------------------------------------------------------------
    # Line-width legend (lower-left corner)
    # -------------------------------------------------------------
    leg_n = 3
    t_leg = np.linspace(transformed.min(), transformed.max(), leg_n)
    v_leg = (10 ** t_leg) if use_log_scale else t_leg
    lw_leg = scale(t_leg, transformed.min(), transformed.max(), 0.2, 6.0)

    ll_x = -lim * 0.95
    ll_y = -lim * 0.95
    row_h = lim * 0.07
    seg_w = lim * 0.09
    text_gap = lim * 0.025
    pad = lim * 0.03
    title_h = row_h * 0.9

    box_h = row_h * leg_n + title_h + pad * 2
    box_w = seg_w + lim * 0.32

    ax.add_patch(FancyBboxPatch(
        (ll_x - pad, ll_y - pad), box_w, box_h,
        boxstyle="round,pad=0.1",
        fc="white", ec="#888888", lw=0.8, zorder=6, clip_on=False,
    ))
    ax.text(
        ll_x + (box_w - 2 * pad) / 2,
        ll_y + row_h * leg_n + pad * 0.6,
        "Donation Amount",
        ha="center", va="bottom", fontsize=14, fontweight="bold", zorder=7,
    )
    for k, (lw_k, v_k) in enumerate(zip(lw_leg, v_leg)):
        y_k = ll_y + k * row_h
        ax.plot(
            [ll_x, ll_x + seg_w], [y_k, y_k],
            color="black", linewidth=lw_k, solid_capstyle="round", zorder=7,
        )
        ax.text(
            ll_x + seg_w + text_gap, y_k,
            f"${v_k:,.0f}", va="center", fontsize=14, zorder=7,
        )

    ax.text(
        0, 0, org_name,
        ha="center", va="center", fontsize=14, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="black", lw=1.5),
        zorder=5,
    )

    if subtitle is None:
        subtitle = f"{n} Donors (top {label_top_n} by amount labeled)"

    fig.text(0.5, 0.95, org_name, fontsize=20, fontweight="bold", ha="center")
    fig.text(0.5, 0.925, subtitle, fontsize=13, ha="center")

    # -------------------------------------------------------------
    # Save
    # -------------------------------------------------------------
    os.makedirs(output_folder, exist_ok=True)
    if filename is None:
        slug = "".join(c if c.isalnum() else "_" for c in org_name.lower()).strip("_")
        filename = f"{slug}_donor_chart.png"
    if not filename.lower().endswith(".png"):
        filename += ".png"

    out_path = os.path.join(output_folder, filename)
    plt.tight_layout()
    plt.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)

    return out_path


if __name__ == "__main__":
    # Example usage with simulated data
    rng = np.random.default_rng(0)
    example_data = {
        f"Nonprofit {i+1}": float(np.round(rng.pareto(2.0) * 5000 + 500, -2))
        for i in range(150)
    }

    path = make_radial_donor_chart(
        org_name="Your Organization",
        data=example_data,
        output_folder="/mnt/user-data/outputs",
    )
    print(f"Saved to {path}")
