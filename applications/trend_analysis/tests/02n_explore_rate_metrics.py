import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
import arviz as az
import os
import warnings
warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Publication style – journal-ready (7" double-column figures, 300 DPI)
# Color palette: ColorBrewer RdBu diverging, colorblind-safe
# ---------------------------------------------------------------------------
COL_EXPAND  = "#2166ac"   # deep blue  → agricultural expansion
COL_LOSS    = "#d6604d"   # muted red-orange → agricultural loss
COL_NEUTRAL = "#878787"   # neutral grey for reference / minor elements

EXPAND_LIGHT = "#d1e5f0"  # light blue tint for quadrant backgrounds
LOSS_LIGHT   = "#fddbc7"  # light orange tint for quadrant backgrounds

SPINE_GRAY   = "#444444"
GRID_ALPHA   = 0.35

def set_publication_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",   # clean superscripts without full LaTeX
        "axes.linewidth": 0.8,
        "axes.edgecolor": SPINE_GRAY,
        "axes.labelweight": "normal",
        "axes.titleweight": "bold",
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "legend.fontsize": 8.5,
        "legend.frameon": False,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.05,
    })


# ---------------------------------------------------------------------------
# Province metadata
# ---------------------------------------------------------------------------
prov_abbr = {
    "Newfoundland and Labrador": "NL", "Prince Edward Island": "PEI",
    "Nova Scotia": "NS",              "New Brunswick": "NB",
    "Quebec": "QC",                   "Ontario": "ON",
    "Manitoba": "MB",                 "Saskatchewan": "SK",
    "Alberta": "AB",                  "British Columbia": "BC"
}

prov_codes = {
    "Newfoundland and Labrador": 10, "Prince Edward Island": 11,
    "Nova Scotia": 12,               "New Brunswick": 13,
    "Quebec": 24,                    "Ontario": 35,
    "Manitoba": 46,                  "Saskatchewan": 47,
    "Alberta": 48,                   "British Columbia": 59
}

START_YEAR = 2010
TRACE_DIR  = "./data/posterior_traces_ag_aafc_province"
LULC_CSV   = "./data/lulc_area_by_province_year.csv"


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load_demographics():
    df = pd.read_csv("./data/statcan_census_province_demographics.csv")
    data = {}
    for _, row in df.iterrows():
        prov_name = row['province']
        if prov_name not in prov_codes:
            continue
        avg_pop  = (row['population_2016'] + row['population_2021']) / 2.0
        area_mha = row['land_area_km2'] / 10000.0
        code     = prov_codes[prov_name]
        data[code] = {"name": prov_abbr[prov_name], "area_mha": area_mha, "pop": avg_pop}
    return data


def extract_rates(prov_data):
    df    = pd.read_csv(LULC_CSV)
    df_ag = df[(df["lulc"] == 3) & (df["time"] >= START_YEAR)]
    results = []
    for code, info in prov_data.items():
        group = df_ag[df_ag["province"] == code].sort_values("time")
        if group.empty:
            continue
        base_ag_ha  = group["area_hectares"].astype(float).values[-1]
        
        # Linear trace for absolute rate
        lin_trace_file = os.path.join(TRACE_DIR, f"linear_trace_province_{code}.nc")
        if not os.path.exists(lin_trace_file):
            lin_trace_file = os.path.join(TRACE_DIR, f"linear_trace_province_{float(code)}.nc")
            
        # Log-linear trace for relative rate
        loglin_trace_file = os.path.join(TRACE_DIR, f"loglinear_trace_province_{code}.nc")
        if not os.path.exists(loglin_trace_file):
            loglin_trace_file = os.path.join(TRACE_DIR, f"loglinear_trace_province_{float(code)}.nc")
            
        if not os.path.exists(lin_trace_file) or not os.path.exists(loglin_trace_file):
            continue
            
        post_lin        = az.from_netcdf(lin_trace_file).posterior
        b_lin           = post_lin['b'].values.flatten()
        abs_rate_ha_yr  = np.mean(b_lin)
        
        post_loglin     = az.from_netcdf(loglin_trace_file).posterior
        b_loglin        = post_loglin['b'].values.flatten()
        rel_rate_pct_yr = np.mean(b_loglin) * 100
        
        results.append({
            "code": code, "name": info["name"],
            "area_mha": info["area_mha"], "pop": info["pop"],
            "base_ag_ha": base_ag_ha,
            "abs_rate_ha_yr": abs_rate_ha_yr,
            "rel_rate_pct_yr": rel_rate_pct_yr
        })
    return pd.DataFrame(results)


# ---------------------------------------------------------------------------
# Helper: style axes uniformly
# ---------------------------------------------------------------------------
def _clean_axes(ax, remove_spines=("top", "right")):
    for sp in remove_spines:
        ax.spines[sp].set_visible(False)
    for sp in set(ax.spines) - set(remove_spines):
        ax.spines[sp].set_linewidth(0.8)
        ax.spines[sp].set_color(SPINE_GRAY)
    ax.tick_params(length=3, width=0.8, color=SPINE_GRAY, labelcolor="#222222")


def _bar_colors(values):
    return [COL_EXPAND if v >= 0 else COL_LOSS for v in values]


def _add_bar_labels(ax, rects, values, fmt="{:+.2f}", offset_frac=0.015,
                    fontsize=7.5, x_range=None):
    """Place value labels just outside the end of each horizontal bar."""
    if x_range is None:
        x_range = ax.get_xlim()[1] - ax.get_xlim()[0]
    pad = x_range * offset_frac
    for rect, val in zip(rects, values):
        w = rect.get_width()
        x = w + pad if w >= 0 else w - pad
        ha = "left" if w >= 0 else "right"
        ax.text(x, rect.get_y() + rect.get_height() / 2,
                fmt.format(val), va="center", ha=ha,
                fontsize=fontsize, color="#222222")


# ---------------------------------------------------------------------------
# Figure 1 – Provincial Physical Footprint
# ---------------------------------------------------------------------------
def plot_idea1(df, out_dir):
    df = df.copy()
    df['pct_prov_per_decade'] = (df['abs_rate_ha_yr'] * 10 / (df['area_mha'] * 1e6)) * 100
    df_s = df.sort_values("pct_prov_per_decade")

    fig, ax = plt.subplots(figsize=(7, 4.2))
    colors  = _bar_colors(df_s['pct_prov_per_decade'])
    rects   = ax.barh(df_s['name'], df_s['pct_prov_per_decade'],
                      color=colors, linewidth=0, height=0.6, zorder=3)

    ax.axvline(0, color=SPINE_GRAY, linewidth=1.0, zorder=2)
    ax.grid(axis='x', linestyle='--', linewidth=0.5, alpha=GRID_ALPHA, zorder=1)

    x_range = df_s['pct_prov_per_decade'].abs().max() * 2.4
    ax.set_xlim(-x_range / 2 * 0.85, x_range / 2 * 1.25)
    _add_bar_labels(ax, rects, df_s['pct_prov_per_decade'],
                    fmt="{:+.4f}%", x_range=x_range, fontsize=7)

    ax.set_title("Provincial Physical Footprint", fontweight="bold", pad=6)
    ax.set_xlabel("Net change in agricultural area\n(% of total provincial landmass, per decade)")
    ax.set_ylabel("")

    # Legend patches
    leg = [mpatches.Patch(facecolor=COL_EXPAND, label="Expansion"),
           mpatches.Patch(facecolor=COL_LOSS,   label="Contraction")]
    ax.legend(handles=leg, loc="lower right", fontsize=8, handlelength=1.2)

    _clean_axes(ax, remove_spines=("top", "right", "left"))
    ax.spines['bottom'].set_visible(True)
    ax.yaxis.set_tick_params(length=0)

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "idea1_prov_area.png"))
    plt.close()
    print("  ✓ idea1_prov_area.png")


# ---------------------------------------------------------------------------
# Figure 2 – Per Capita Human Impact
# ---------------------------------------------------------------------------
def plot_idea2(df, out_dir):
    df = df.copy()
    df['m2_per_capita'] = (df['abs_rate_ha_yr'] * 10000) / df['pop']
    df_s = df.sort_values("m2_per_capita")

    fig, ax = plt.subplots(figsize=(7, 4.2))
    colors  = _bar_colors(df_s['m2_per_capita'])
    rects   = ax.barh(df_s['name'], df_s['m2_per_capita'],
                      color=colors, linewidth=0, height=0.6, zorder=3)

    ax.axvline(0, color=SPINE_GRAY, linewidth=1.0, zorder=2)
    ax.grid(axis='x', linestyle='--', linewidth=0.5, alpha=GRID_ALPHA, zorder=1)

    x_range = df_s['m2_per_capita'].abs().max() * 2.4
    ax.set_xlim(-x_range / 2 * 0.15, x_range / 2 * 1.25)
    _add_bar_labels(ax, rects, df_s['m2_per_capita'],
                    fmt="{:+.2f}", x_range=x_range, fontsize=7)

    ax.set_title("Per Capita Agricultural Land Change", fontweight="bold", pad=6)
    ax.set_xlabel(r"Net agricultural land change ($m^{2}$ person$^{-1}$ yr$^{-1}$)")
    ax.set_ylabel("")

    leg = [mpatches.Patch(facecolor=COL_EXPAND, label="Expansion"),
           mpatches.Patch(facecolor=COL_LOSS,   label="Contraction")]
    ax.legend(handles=leg, loc="lower right", fontsize=8, handlelength=1.2)

    _clean_axes(ax, remove_spines=("top", "right", "left"))
    ax.spines['bottom'].set_visible(True)
    ax.yaxis.set_tick_params(length=0)

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "idea2_per_capita.png"))
    plt.close()
    print("  ✓ idea2_per_capita.png")


# ---------------------------------------------------------------------------
# Figure 3 – National Share: diverging butterfly bar chart
#            (replaces pie charts — far more readable for publication)
# ---------------------------------------------------------------------------
def plot_idea3(df, out_dir):
    gains  = df[df['abs_rate_ha_yr'] > 0].copy()
    losses = df[df['abs_rate_ha_yr'] < 0].copy()

    total_gain = gains['abs_rate_ha_yr'].sum()
    total_loss = losses['abs_rate_ha_yr'].abs().sum()

    gains['share']  = (gains['abs_rate_ha_yr'] / total_gain) * 100
    losses['share'] = (losses['abs_rate_ha_yr'].abs() / total_loss) * 100

    # Sort from smallest to largest share so the chart reads naturally
    gains_s  = gains.sort_values("share")
    losses_s = losses.sort_values("share")

    # Build a unified province list and signed share values
    # Gains on right (+), losses on left (-)
    all_provs  = list(gains_s['name']) + list(losses_s['name'])
    gain_vals  = {r['name']:  r['share'] for _, r in gains_s.iterrows()}
    loss_vals  = {r['name']: -r['share'] for _, r in losses_s.iterrows()}

    # Order: losses bottom, gains top (sorted by magnitude within each group)
    ordered = list(losses_s.sort_values("share", ascending=False)['name']) + \
              list(gains_s.sort_values("share")['name'])
    values  = [gain_vals.get(p, loss_vals.get(p, 0)) for p in ordered]
    colors  = [COL_EXPAND if v > 0 else COL_LOSS for v in values]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    rects   = ax.barh(ordered, values, color=colors,
                      linewidth=0, height=0.65, zorder=3)

    ax.axvline(0, color=SPINE_GRAY, linewidth=1.0, zorder=4)
    ax.grid(axis='x', linestyle='--', linewidth=0.5, alpha=GRID_ALPHA, zorder=1)

    # Horizontal divider between losers and gainers
    n_loss = len(losses_s)
    ax.axhline(n_loss - 0.5, color="#aaaaaa", linewidth=0.8, linestyle=':', zorder=2)

    # Section labels
    x_max = max(abs(v) for v in values) * 1.6
    ax.text( x_max * 0.52, n_loss + 0.5, "Expansion", color=COL_EXPAND,
            fontsize=8, fontweight="bold", va="center")
    ax.text(-x_max * 0.52, n_loss - 1.5, "Contraction", color=COL_LOSS,
            fontsize=8, fontweight="bold", va="center", ha="right")

    # Value labels
    x_range = x_max * 2
    _add_bar_labels(ax, rects, values, fmt="{:+.1f}%",
                    x_range=x_range, offset_frac=0.012, fontsize=7.5)

    ax.set_xlim(-x_max, x_max)
    ax.set_title("National Share of Agricultural Land Change", fontweight="bold", pad=6)
    ax.set_xlabel("Share of national expansion or contraction (%)")
    ax.set_ylabel("")

    _clean_axes(ax, remove_spines=("top", "right", "left"))
    ax.spines['bottom'].set_visible(True)
    ax.yaxis.set_tick_params(length=0)

    # Annotate totals in a small text box
    note = (f"Total national expansion: {total_gain:,.0f} ha/yr\n"
            f"Total national contraction: {total_loss:,.0f} ha/yr")
    ax.text(0.98, 0.02, note, transform=ax.transAxes,
            ha="right", va="bottom", fontsize=7, color="#555555",
            linespacing=1.5)

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "idea3_national_share.png"))
    plt.close()
    print("  ✓ idea3_national_share.png")


# ---------------------------------------------------------------------------
# Figure 4 – Bivariate scatter: absolute vs. relative rate
# ---------------------------------------------------------------------------
def plot_idea4(df, out_dir):
    fig, ax = plt.subplots(figsize=(5.5, 5.5))

    # ── Bubble sizing ───────────────────────────────────────────────────────
    S_MIN, S_MAX = 30, 220
    sqrt_areas   = np.sqrt(df['base_ag_ha'].values)
    sqrt_min, sqrt_max = sqrt_areas.min(), sqrt_areas.max()

    def _to_marker_size(raw_sqrt):
        return S_MIN + (raw_sqrt - sqrt_min) / (sqrt_max - sqrt_min) * (S_MAX - S_MIN)

    sizes = _to_marker_size(sqrt_areas)

    colors = [COL_EXPAND if v > 0 else COL_LOSS for v in df['abs_rate_ha_yr']]
    ax.scatter(df['abs_rate_ha_yr'], df['rel_rate_pct_yr'],
               s=sizes, c=colors, edgecolors='white',
               linewidths=0.9, alpha=0.88, zorder=4)

    # ── Reference lines ─────────────────────────────────────────────────────
    ax.axhline(0, color=SPINE_GRAY, linewidth=0.9, linestyle='--', zorder=2)
    ax.axvline(0, color=SPINE_GRAY, linewidth=0.9, linestyle='--', zorder=2)

    # ── Quadrant shading ────────────────────────────────────────────────────
    max_x = df['abs_rate_ha_yr'].abs().max() * 1.28
    max_y = df['rel_rate_pct_yr'].abs().max() * 1.45
    ax.set_xlim(-max_x, max_x)
    ax.set_ylim(-max_y, max_y)

    ax.fill_betweenx([-max_y, 0], -max_x, 0,    color=LOSS_LIGHT,   alpha=0.40, zorder=1)
    ax.fill_betweenx([0,  max_y],  0, max_x,    color=EXPAND_LIGHT, alpha=0.40, zorder=1)

    # ── Quadrant corner labels ───────────────────────────────────────────────
    q_kw = dict(fontsize=7.5, color="#777777", style="italic", zorder=3)
    ax.text( max_x * 0.97,  max_y * 0.97, "Large & fast\nexpansion",
             ha="right", va="top",    **q_kw)
    ax.text(-max_x * 0.97, -max_y * 0.97, "Large & fast\ncontraction",
             ha="left",  va="bottom", **q_kw)
    ax.text(-max_x * 0.97,  max_y * 0.97, "Small but fast\nexpansion",
             ha="left",  va="top",    **q_kw)
    ax.text( max_x * 0.97, -max_y * 0.97, "Large absolute\ncontraction",
             ha="right", va="bottom", **q_kw)

    # ── Group ellipses ───────────────────────────────────────────────────────
    pv = {r['name']: (r['abs_rate_ha_yr'], r['rel_rate_pct_yr'])
          for _, r in df.iterrows()}

    group_defs = [
        dict(members=["SK", "AB"],          color=COL_EXPAND,
             label="Prairie\nExpansion",    lx=6481,  ly= 0.155, lha="center", lva="bottom",
             min_pad_x=1350, min_pad_y=0.09),   # +50%
        dict(members=["ON", "QC"],          color=COL_LOSS,
             label="Central\nContraction",  lx=-4850, ly=-0.260, lha="center", lva="top",
             min_pad_x=1400, min_pad_y=0.06),
        dict(members=["NB", "NL"],          color=COL_EXPAND,
             label="High-rate\nsmall-scale", lx=950,  ly= 0.400, lha="left",   lva="bottom",
             min_pad_x=455,  min_pad_y=0.104),  # +30%
        dict(members=["NS", "PEI", "MB", "BC"], color="#888888",
             label="Marginal\nChange",      lx=-390,  ly= 0.130, lha="right",  lva="bottom",
             min_pad_x=375,  min_pad_y=0.09),   # +50%, label top-left
    ]

    for g in group_defs:
        xs = [pv[p][0] for p in g["members"] if p in pv]
        ys = [pv[p][1] for p in g["members"] if p in pv]
        if not xs:
            continue
        cx, cy = np.mean(xs), np.mean(ys)
        half_w = max(max(abs(x - cx) for x in xs) * 1.5, g["min_pad_x"])
        half_h = max(max(abs(y - cy) for y in ys) * 1.5, g["min_pad_y"])
        el = mpatches.Ellipse(
            xy=(cx, cy), width=half_w * 2, height=half_h * 2,
            fill=False, edgecolor=g["color"],
            linewidth=1.2, linestyle="--", alpha=0.65, zorder=3
        )
        ax.add_patch(el)
        ax.text(g["lx"], g["ly"], g["label"],
                ha=g["lha"], va=g["lva"],
                fontsize=7, color=g["color"], fontweight="bold",
                alpha=0.85, zorder=5)

    # ── Province labels ──────────────────────────────────────────────────────
    stroke = [pe.withStroke(linewidth=2.5, foreground='white')]
    label_offsets = {
        "SK" : ( 170,  0.005), "AB" : (-180, -0.028), "ON" : (-320,  0.013),
        "QC" : ( 180,  0.005), "NB" : (  90,  0.012), "NL" : (  90,  0.010),
        "NS" : (  90,  0.012), "PEI": (  90, -0.018), "BC" : (  90,  0.005),
        "MB" : (  90,  0.005),
    }
    for _, row in df.iterrows():
        dx, dy = label_offsets.get(row['name'], (90, 0.010))
        ax.annotate(
            row['name'],
            xy=(row['abs_rate_ha_yr'], row['rel_rate_pct_yr']),
            xytext=(row['abs_rate_ha_yr'] + dx, row['rel_rate_pct_yr'] + dy),
            fontsize=8.5, fontweight="bold", color="#1a1a1a",
            path_effects=stroke, zorder=6,
            arrowprops=dict(arrowstyle="-", color="#bbbbbb",
                            lw=0.6, relpos=(0, 0.5)) if abs(dx) > 130 else None,
        )

    # ── Bubble-size legend (lower-center, with border) ───────────────────────
    # Two reference circles at their true proportional sizes; readers infer
    # the scale from these two anchors without needing the large 20 Mha circle.
    ref_areas  = np.array([1e5, 5e6])
    ref_labels = ["100 k ha", "5 Mha"]
    ref_sizes  = _to_marker_size(np.sqrt(ref_areas))   # no capping needed

    legend_handles = [
        plt.scatter([], [], s=s, c="#aaaaaa", edgecolors="white",
                    linewidths=0.9, alpha=0.9)
        for s in ref_sizes
    ]
    ax.legend(
        legend_handles, ref_labels,
        title="Base agricultural area", title_fontsize=7.5, fontsize=7.5,
        loc="lower center",
        bbox_to_anchor=(0.50, 0.01),
        ncol=2,
        handletextpad=0.5, columnspacing=1.2,
        borderpad=0.9,
        frameon=True, framealpha=0.90, edgecolor="#bbbbbb",
    )

    ax.set_title("Absolute vs. Relative Rate of Change", fontweight="bold", pad=6)
    ax.set_xlabel(r"Absolute rate of change (ha yr$^{-1}$)")
    ax.set_ylabel(r"Relative rate of change (% yr$^{-1}$)")

    ax.grid(linestyle='--', linewidth=0.4, alpha=GRID_ALPHA, zorder=0)
    _clean_axes(ax, remove_spines=("top", "right"))

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "idea4_bivariate.png"))
    plt.close()
    print("  ✓ idea4_bivariate.png")


# ---------------------------------------------------------------------------
# LaTeX tables (unchanged logic, cleaned formatting)
# ---------------------------------------------------------------------------
def export_latex_tables(df, out_dir):
    # Idea 1
    df['pct_prov_per_decade'] = (df['abs_rate_ha_yr'] * 10 / (df['area_mha'] * 1e6)) * 100
    lines1 = [
        "\\begin{table}[h]",
        "    \\centering",
        "    \\caption{Percentage of Total Provincial Landmass Transitioning per Decade}",
        "    \\begin{tabular}{lrrr}",
        "        \\hline",
        "        \\textbf{Province} & \\textbf{Rate (ha yr$^{-1}$)} & \\textbf{Total Area (Mha)} & \\textbf{\\% per Decade} \\\\",
        "        \\hline"
    ]
    for _, row in df.sort_values("pct_prov_per_decade", ascending=False).iterrows():
        lines1.append(f"        {row['name']} & {row['abs_rate_ha_yr']:+.1f} & {row['area_mha']:.2f} & {row['pct_prov_per_decade']:+.4f}\\% \\\\")
    lines1.extend(["        \\hline", "    \\end{tabular}", "\\end{table}"])
    with open(os.path.join(out_dir, "idea1_prov_area.txt"), "w") as f:
        f.write("\n".join(lines1))

    # Idea 2
    df['m2_per_capita'] = (df['abs_rate_ha_yr'] * 10000) / df['pop']
    lines2 = [
        "\\begin{table}[h]",
        "    \\centering",
        "    \\caption{Net Agricultural Land Change per Capita}",
        "    \\begin{tabular}{lrrr}",
        "        \\hline",
        "        \\textbf{Province} & \\textbf{Rate (ha yr$^{-1}$)} & \\textbf{Avg. Population} & \\textbf{$m^{2}$ person$^{-1}$ yr$^{-1}$} \\\\",
        "        \\hline"
    ]
    for _, row in df.sort_values("m2_per_capita", ascending=False).iterrows():
        lines2.append(f"        {row['name']} & {row['abs_rate_ha_yr']:+.1f} & {int(row['pop']):,} & {row['m2_per_capita']:+.2f} \\\\")
    lines2.extend(["        \\hline", "    \\end{tabular}", "\\end{table}"])
    with open(os.path.join(out_dir, "idea2_per_capita.txt"), "w") as f:
        f.write("\n".join(lines2))

    # Idea 3
    gains      = df[df['abs_rate_ha_yr'] > 0]
    losses     = df[df['abs_rate_ha_yr'] < 0]
    total_gain = gains['abs_rate_ha_yr'].sum()
    total_loss = losses['abs_rate_ha_yr'].abs().sum()
    lines3 = [
        "\\begin{table}[h]",
        "    \\centering",
        "    \\caption{Share of National Agricultural Expansion and Contraction}",
        "    \\begin{tabular}{llrr}",
        "        \\hline",
        "        \\textbf{Direction} & \\textbf{Province} & \\textbf{Rate (ha yr$^{-1}$)} & \\textbf{National Share (\\%)} \\\\",
        "        \\hline"
    ]
    for _, row in gains.sort_values("abs_rate_ha_yr", ascending=False).iterrows():
        share = (row['abs_rate_ha_yr'] / total_gain) * 100
        lines3.append(f"        Expansion & {row['name']} & {row['abs_rate_ha_yr']:+.1f} & {share:.1f}\\% \\\\")
    lines3.append("        \\hline")
    for _, row in losses.sort_values("abs_rate_ha_yr", ascending=True).iterrows():
        share = (abs(row['abs_rate_ha_yr']) / total_loss) * 100
        lines3.append(f"        Contraction & {row['name']} & {row['abs_rate_ha_yr']:+.1f} & {share:.1f}\\% \\\\")
    lines3.extend(["        \\hline", "    \\end{tabular}", "\\end{table}"])
    with open(os.path.join(out_dir, "idea3_national_share.txt"), "w") as f:
        f.write("\n".join(lines3))

    # Idea 4
    lines4 = [
        "\\begin{table}[h]",
        "    \\centering",
        "    \\caption{Absolute vs.\\ Relative Agricultural Land Change Rate by Province}",
        "    \\begin{tabular}{lrrr}",
        "        \\hline",
        "        \\textbf{Province} & \\textbf{Base Ag.\\ Area (ha)} & \\textbf{Absolute Rate (ha yr$^{-1}$)} & \\textbf{Relative Rate (\\% yr$^{-1}$)} \\\\",
        "        \\hline"
    ]
    for _, row in df.sort_values("abs_rate_ha_yr", ascending=False).iterrows():
        lines4.append(f"        {row['name']} & {row['base_ag_ha']:,.0f} & {row['abs_rate_ha_yr']:+.1f} & {row['rel_rate_pct_yr']:+.3f}\\% \\\\")
    lines4.extend(["        \\hline", "    \\end{tabular}", "\\end{table}"])
    with open(os.path.join(out_dir, "idea4_bivariate.txt"), "w") as f:
        f.write("\n".join(lines4))

    print("  ✓ LaTeX tables exported")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    set_publication_style()
    out_dir   = "./figs/metrics_exploration"
    os.makedirs(out_dir, exist_ok=True)

    print("Loading census demographics...")
    prov_data = load_demographics()

    print("Extracting AAFC data and posterior traces...")
    df = extract_rates(prov_data)
    if df.empty:
        print("No data extracted. Make sure trace files exist.")
        return

    print("Generating figures...")
    plot_idea1(df, out_dir)
    plot_idea2(df, out_dir)
    plot_idea3(df, out_dir)
    plot_idea4(df, out_dir)

    print("Exporting LaTeX tables...")
    export_latex_tables(df, out_dir)

    print(f"\nDone. Publication-ready figures saved to: {out_dir}/")


if __name__ == "__main__":
    main()
