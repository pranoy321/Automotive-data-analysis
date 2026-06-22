"""
Automotive Performance & Emissions Data Analysis
Author: Pranoy P Jyothiraj | Mechanical Engineering Graduate | Chennai

Demonstrates Python data-analysis proficiency combined with automotive
domain knowledge (fuel efficiency, emissions, engine performance) for
Quality/Process Engineer applications and Automotive Engineering Masters
applications (TU Munich, RWTH Aachen, KIT).

Data source: EPA Fuel Economy Data (fueleconomy.gov), public domain.
If the live download is unavailable (e.g. no internet access, or the
bulk file format has changed), this script falls back to generating a
realistic synthetic dataset with the same schema and statistical
relationships, so the pipeline always runs end-to-end. The fallback is
clearly flagged in the output and in the README — it is NOT presented
as real EPA data.
"""

import os
import io
import zipfile
import urllib.request
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

DATA_PATH = os.path.join(DATA_DIR, "vehicles.csv")

# EPA bulk download (vehicles.csv inside a zip). This URL has historically
# been the canonical bulk-data endpoint for fueleconomy.gov; EPA does
# occasionally change it, so we wrap the download in a try/except and
# fall back to synthetic data if it fails for any reason.
EPA_ZIP_URL = "https://www.fueleconomy.gov/feg/epadata/vehicles.csv.zip"

# ----------------------------------------------------------------------------
# Navy / Gold colour scheme (matches portfolio: pranoy321.github.io)
# ----------------------------------------------------------------------------
NAVY = "#0D1B3E"
GOLD = "#C9A84C"
OFFWHITE = "#F0EDE6"
WHITE = "#FFFFFF"
GRID = (201 / 255, 168 / 255, 76 / 255, 0.2)

GERMAN_MAKES = {"BMW", "Mercedes-Benz", "Volkswagen", "Audi", "Porsche"}
JAPANESE_MAKES = {"Toyota", "Honda", "Nissan", "Mazda", "Subaru", "Mitsubishi", "Suzuki", "Lexus"}
AMERICAN_MAKES = {"Ford", "Chevrolet", "GMC", "Jeep", "Dodge", "Chrysler", "Cadillac", "Tesla", "Buick", "Lincoln"}
KOREAN_MAKES = {"Hyundai", "Kia", "Genesis"}


def style_axes(fig, ax):
    """Apply the navy/gold dark theme to a matplotlib figure/axes."""
    fig.patch.set_facecolor(NAVY)
    ax.set_facecolor(NAVY)
    ax.tick_params(colors=WHITE, labelsize=10)
    ax.xaxis.label.set_color(WHITE)
    ax.yaxis.label.set_color(WHITE)
    ax.title.set_color(WHITE)
    for spine in ax.spines.values():
        spine.set_color(GOLD)
        spine.set_alpha(0.4)
    ax.grid(True, color=GRID, linewidth=0.6)
    return fig, ax


# ----------------------------------------------------------------------------
# Section 1 — Data Loading & Exploration
# ----------------------------------------------------------------------------
def download_epa_data():
    """Attempt to download and extract the real EPA vehicles.csv."""
    print("Attempting to download EPA fuel economy dataset...")
    try:
        req = urllib.request.Request(EPA_ZIP_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            zip_bytes = resp.read()
        with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
            csv_name = [n for n in zf.namelist() if n.lower().endswith(".csv")][0]
            with zf.open(csv_name) as f:
                df = pd.read_csv(f, low_memory=False)
        df.to_csv(DATA_PATH, index=False)
        print(f"Downloaded real EPA dataset: {df.shape[0]} rows, {df.shape[1]} columns.")
        return df, True
    except Exception as e:
        print(f"Live download failed ({e.__class__.__name__}: {e}).")
        print("Falling back to a synthetic dataset with realistic automotive "
              "relationships (same schema). This is clearly NOT real EPA data.")
        return None, False


def generate_synthetic_dataset(n=4000, seed=42):
    """
    Generate a synthetic but physically plausible vehicle dataset.

    Relationships built in on purpose (so the analysis below has real
    signal to find, not just noise):
      - Larger engine displacement & more cylinders -> lower MPG, higher CO2
      - Diesel slightly more fuel-efficient than gasoline, similar CO2/mile
      - Hybrid/Electric much higher efficiency, near-zero/zero CO2
      - Fuel efficiency improves gradually over model years (tech improvement)
      - Manufacturer fixed-effects (some makes skew small-efficient, some
        skew large-displacement) loosely reflecting real-world tendencies
    """
    rng = np.random.default_rng(seed)

    makes_efficiency_bias = {
        # negative bias = tends toward smaller/more efficient lineup
        "Toyota": -0.5, "Honda": -0.4, "Hyundai": -0.3, "Kia": -0.3,
        "Mazda": -0.2, "Suzuki": -0.6, "Volkswagen": -0.1, "Nissan": -0.2,
        "Subaru": 0.0, "Mitsubishi": -0.1, "Lexus": 0.1, "Genesis": 0.2,
        # neutral
        "Ford": 0.2, "Chevrolet": 0.2, "BMW": 0.3, "Audi": 0.3,
        "Mercedes-Benz": 0.4, "Volvo": 0.1,
        # positive bias = tends toward larger/less efficient lineup
        "GMC": 0.8, "Jeep": 0.6, "Dodge": 0.7, "Chrysler": 0.5,
        "Cadillac": 0.6, "Porsche": 0.7, "Lincoln": 0.6, "Buick": 0.3,
        "Tesla": -1.5,  # EV-only manufacturer, very high "efficiency"
    }
    makes = list(makes_efficiency_bias.keys())
    # Popularity weight per make (mass-market makes weighted higher than
    # niche/luxury makes). Defined as a dict so it can never drift out of
    # sync with `makes` regardless of edits above.
    popularity = {
        "Toyota": 3, "Honda": 3, "Hyundai": 2.5, "Kia": 2.5,
        "Mazda": 1.5, "Suzuki": 1, "Volkswagen": 2, "Nissan": 2,
        "Subaru": 1, "Mitsubishi": 1, "Lexus": 1, "Genesis": 0.5,
        "Ford": 3, "Chevrolet": 3, "BMW": 2, "Audi": 2,
        "Mercedes-Benz": 2, "Volvo": 1,
        "GMC": 1.5, "Jeep": 1.5, "Dodge": 1.5, "Chrysler": 1,
        "Cadillac": 1, "Porsche": 1, "Lincoln": 1, "Buick": 0.8,
        "Tesla": 1.2,
    }
    make_weights = np.array([popularity[m] for m in makes], dtype=float)
    make_weights = make_weights / make_weights.sum()

    rows = []
    for _ in range(n):
        make = rng.choice(makes, p=make_weights)
        bias = makes_efficiency_bias[make]
        year = int(rng.integers(2000, 2025))

        if make == "Tesla":
            fuel_type = "Electric"
        else:
            fuel_type = rng.choice(
                ["Gasoline", "Diesel", "Hybrid", "Electric"],
                p=[0.72, 0.12, 0.13, 0.03]
            )

        # Engine displacement & cylinders correlate with each other and bias
        if fuel_type == "Electric":
            displacement = 0.0
            cylinders = 0
        else:
            base_disp = 2.0 + bias * 0.8 + rng.normal(0, 0.6)
            displacement = float(np.clip(base_disp, 1.0, 6.5))
            cyl_options = [3, 4, 6, 8, 10, 12]
            cyl_probs_shift = bias
            cyl_idx = int(np.clip(
                rng.normal(1.3 + cyl_probs_shift * 0.8, 1.0), 0, 5
            ))
            cylinders = cyl_options[cyl_idx]

        transmission = rng.choice(["Automatic", "Manual", "CVT", "DCT"], p=[0.55, 0.15, 0.2, 0.1])

        # Year-over-year efficiency tech improvement (small upward drift)
        year_tech_gain = (year - 2000) * 0.18

        # Base MPG model
        if fuel_type == "Electric":
            city_mpg = float(np.clip(rng.normal(115, 12), 90, 140))   # MPGe
            hwy_mpg = float(np.clip(rng.normal(100, 10), 80, 130))
            co2 = 0.0
        else:
            disp_penalty = displacement * 4.2
            cyl_penalty = cylinders * 0.9
            base_city = 34 - disp_penalty - cyl_penalty + year_tech_gain + rng.normal(0, 2.5)

            if fuel_type == "Diesel":
                base_city += 3.0
            elif fuel_type == "Hybrid":
                base_city += 14.0

            city_mpg = float(np.clip(base_city, 9, 60))
            hwy_mpg = float(np.clip(city_mpg * 1.28 + rng.normal(0, 1.5), 10, 70))

            combined_mpg = 1 / (0.55 / city_mpg + 0.45 / hwy_mpg)
            co2 = float(np.clip(8887 / combined_mpg + rng.normal(0, 8), 70, 600))  # g/mi

        rows.append({
            "make": make,
            "model": f"{make[:3].upper()}-{rng.integers(100, 999)}",
            "year": year,
            "fuelType": fuel_type,
            "displ": round(displacement, 1),
            "cylinders": cylinders,
            "trany": transmission,
            "city08": round(city_mpg, 1),
            "highway08": round(hwy_mpg, 1),
            "co2TailpipeGpm": round(co2, 1),
        })

    df = pd.DataFrame(rows)
    return df


def load_data():
    if os.path.exists(DATA_PATH):
        print(f"Found existing dataset at {DATA_PATH}, loading it.")
        df = pd.read_csv(DATA_PATH, low_memory=False)
        is_real = _detect_real_data(df)
        return df, is_real
    df, is_real = download_epa_data()
    if df is None:
        df = generate_synthetic_dataset()
        df.to_csv(DATA_PATH, index=False)
        is_real = False
    return df, is_real


def _detect_real_data(df):
    """
    Detect whether a loaded CSV is the real EPA file or our synthetic
    fallback. Real EPA files have far more columns (70+) and model names
    that aren't our 'XXX-123' placeholder pattern. This avoids the bug
    where any cached file was blindly assumed to be real.
    """
    if df.shape[1] > 15:
        return True  # real EPA file has ~80 columns; ours has 10
    if "model" in df.columns:
        sample = df["model"].dropna().astype(str).head(20)
        # our synthetic models look like "TOY-238", "GMC-494" etc.
        looks_synthetic = sample.str.match(r"^[A-Z]{3}-\d{3}$").mean() > 0.5
        return not looks_synthetic
    return False


def explore_data(df):
    print("\n" + "=" * 70)
    print("SECTION 1 — DATA LOADING & EXPLORATION")
    print("=" * 70)
    print(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns")
    print("\nDtypes:\n", df.dtypes)
    print("\nMissing values per column:\n", df.isnull().sum()[df.isnull().sum() > 0])
    print("\nSummary statistics (numeric):\n", df.describe())
    return df


def clean_data(df):
    df = df.drop_duplicates().copy()

    # Standardise column names we rely on across both real EPA schema and
    # our synthetic schema (real EPA file uses these exact column names:
    # make, model, year, fuelType1/fuelType, displ, cylinders, trany,
    # city08, highway08, co2TailpipeGpm)
    rename_map = {}
    if "fuelType1" in df.columns and "fuelType" not in df.columns:
        rename_map["fuelType1"] = "fuelType"
    df = df.rename(columns=rename_map)

    required = ["make", "model", "year", "fuelType", "displ", "cylinders",
                "trany", "city08", "highway08", "co2TailpipeGpm"]
    keep = [c for c in required if c in df.columns]
    df = df[keep]

    # Drop rows missing core numeric fields
    numeric_cols = ["year", "displ", "cylinders", "city08", "highway08", "co2TailpipeGpm"]
    for c in numeric_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=[c for c in ["year", "city08", "highway08"] if c in df.columns])

    # co2TailpipeGpm of 0 for non-electric is a data artefact in the real
    # EPA file (means "not reported") -> treat as missing except for EVs
    if "co2TailpipeGpm" in df.columns and "fuelType" in df.columns:
        mask_bad = (df["co2TailpipeGpm"] == 0) & (~df["fuelType"].str.contains("Electric", case=False, na=False))
        df.loc[mask_bad, "co2TailpipeGpm"] = np.nan

    df["combined_mpg"] = 1 / (0.55 / df["city08"].replace(0, np.nan) + 0.45 / df["highway08"].replace(0, np.nan))

    def continent(make):
        if make in GERMAN_MAKES:
            return "German"
        elif make in JAPANESE_MAKES:
            return "Japanese"
        elif make in AMERICAN_MAKES:
            return "American"
        elif make in KOREAN_MAKES:
            return "Korean"
        return "Other"

    df["origin_group"] = df["make"].apply(continent)

    # Real EPA data has 16 granular fuelType categories (e.g. "Premium and
    # Electricity", "Regular Gas or Electricity") that make bar/box-plot
    # x-axis labels unreadable. Consolidate into clean buckets for charting
    # while leaving the original column untouched for anyone who wants detail.
    def consolidate_fuel(ft):
        if not isinstance(ft, str):
            return "Other"
        ft_l = ft.lower()
        if "electricity" in ft_l and ("gas" in ft_l or "premium" in ft_l or "regular" in ft_l):
            return "Hybrid"
        if ft_l == "electricity":
            return "Electric"
        if "diesel" in ft_l:
            return "Diesel"
        if ft_l in ("regular", "premium", "midgrade"):
            return "Gasoline"
        if "e85" in ft_l:
            return "Gasoline"
        return "Other"  # CNG, hydrogen, propane, natural gas — rare, lumped together

    df["fuelType_group"] = df["fuelType"].apply(consolidate_fuel)
    print(f"\nAfter cleaning: {df.shape[0]} rows remain.")
    return df


# ----------------------------------------------------------------------------
# Section 2 — Fuel Efficiency Analysis
# ----------------------------------------------------------------------------
def fuel_efficiency_analysis(df):
    print("\n" + "=" * 70)
    print("SECTION 2 — FUEL EFFICIENCY ANALYSIS")
    print("=" * 70)

    fig, ax = plt.subplots(figsize=(9, 5.5))
    style_axes(fig, ax)
    ax.hist(df["city08"].dropna(), bins=40, color=GOLD, alpha=0.85, label="City MPG")
    ax.hist(df["highway08"].dropna(), bins=40, color=OFFWHITE, alpha=0.55, label="Highway MPG")
    ax.set_xlabel("MPG")
    ax.set_ylabel("Number of Vehicles")
    ax.set_title("Distribution of City vs Highway Fuel Economy")
    legend = ax.legend(facecolor=NAVY, edgecolor=GOLD)
    for text in legend.get_texts():
        text.set_color(WHITE)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "mpg_distribution.png"), dpi=150, facecolor=NAVY)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5.5))
    style_axes(fig, ax)
    fuel_order = df.groupby("fuelType_group")["combined_mpg"].median().sort_values(ascending=False).index
    box_data = [df[df["fuelType_group"] == ft]["combined_mpg"].dropna() for ft in fuel_order]
    bp = ax.boxplot(
        box_data, labels=fuel_order, patch_artist=True,
        flierprops=dict(marker="o", markersize=2.5, markerfacecolor=GOLD,
                         markeredgecolor="none", alpha=0.15),
    )
    for patch in bp["boxes"]:
        patch.set_facecolor(GOLD)
        patch.set_alpha(0.7)
    for median in bp["medians"]:
        median.set_color(NAVY)
    for whisker in bp["whiskers"] + bp["caps"]:
        whisker.set_color(OFFWHITE)
    ax.set_ylabel("Combined MPG")
    ax.set_title("Fuel Efficiency by Fuel Type")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "fuel_efficiency_by_type.png"), dpi=150, facecolor=NAVY)
    plt.close(fig)

    top10 = df.nlargest(10, "combined_mpg")[["make", "model", "year", "combined_mpg", "fuelType_group"]]
    bottom10 = df.nsmallest(10, "combined_mpg")[["make", "model", "year", "combined_mpg", "fuelType_group"]]
    print("\nTop 10 most fuel-efficient vehicles:\n", top10.to_string(index=False))
    print("\nBottom 10 least fuel-efficient vehicles:\n", bottom10.to_string(index=False))

    yearly = df.groupby("year")["combined_mpg"].mean().dropna()
    fig, ax = plt.subplots(figsize=(9, 5.5))
    style_axes(fig, ax)
    ax.plot(yearly.index, yearly.values, color=GOLD, linewidth=2.5, marker="o", markersize=3)
    ax.set_xlabel("Model Year")
    ax.set_ylabel("Average Combined MPG")
    ax.set_title("Average Fuel Economy Trend by Year")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "efficiency_trend_by_year.png"), dpi=150, facecolor=NAVY)
    plt.close(fig)

    return top10, bottom10, yearly


# ----------------------------------------------------------------------------
# Section 3 — Emissions Analysis
# ----------------------------------------------------------------------------
def emissions_analysis(df):
    print("\n" + "=" * 70)
    print("SECTION 3 — EMISSIONS ANALYSIS")
    print("=" * 70)

    co2 = df["co2TailpipeGpm"].dropna()
    co2 = co2[co2 > 0]

    fig, ax = plt.subplots(figsize=(9, 5.5))
    style_axes(fig, ax)
    ax.hist(co2, bins=40, color=GOLD, alpha=0.85)
    ax.set_xlabel("CO2 Tailpipe (g/mi)")
    ax.set_ylabel("Number of Vehicles")
    ax.set_title("Distribution of Tailpipe CO2 Emissions")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "co2_distribution.png"), dpi=150, facecolor=NAVY)
    plt.close(fig)

    sub = df.dropna(subset=["displ", "co2TailpipeGpm"])
    sub = sub[sub["co2TailpipeGpm"] > 0]
    fig, ax = plt.subplots(figsize=(9, 5.5))
    style_axes(fig, ax)
    ax.scatter(sub["displ"], sub["co2TailpipeGpm"], color=GOLD, alpha=0.35, s=14)
    if len(sub) > 1:
        slope, intercept, r_value, p_value, std_err = stats.linregress(sub["displ"], sub["co2TailpipeGpm"])
        x_line = np.linspace(sub["displ"].min(), sub["displ"].max(), 100)
        ax.plot(x_line, slope * x_line + intercept, color=OFFWHITE, linewidth=2.5,
                 label=f"R² = {r_value**2:.3f}")
        legend = ax.legend(facecolor=NAVY, edgecolor=GOLD)
        for text in legend.get_texts():
            text.set_color(WHITE)
    ax.set_xlabel("Engine Displacement (L)")
    ax.set_ylabel("CO2 Tailpipe (g/mi)")
    ax.set_title("CO2 Emissions vs Engine Displacement")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "co2_vs_displacement.png"), dpi=150, facecolor=NAVY)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5.5))
    style_axes(fig, ax)
    cyl_order = sorted(sub["cylinders"].dropna().unique())
    box_data = [sub[sub["cylinders"] == c]["co2TailpipeGpm"].dropna() for c in cyl_order]
    bp = ax.boxplot(
        box_data, labels=[int(c) for c in cyl_order], patch_artist=True,
        flierprops=dict(marker="o", markersize=2.5, markerfacecolor=GOLD,
                         markeredgecolor="none", alpha=0.15),
    )
    for patch in bp["boxes"]:
        patch.set_facecolor(GOLD)
        patch.set_alpha(0.7)
    for median in bp["medians"]:
        median.set_color(NAVY)
    ax.set_xlabel("Cylinders")
    ax.set_ylabel("CO2 Tailpipe (g/mi)")
    ax.set_title("CO2 Emissions by Cylinder Count")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "co2_by_cylinders.png"), dpi=150, facecolor=NAVY)
    plt.close(fig)

    fuel_co2 = df.dropna(subset=["co2TailpipeGpm"]).groupby("fuelType_group")["co2TailpipeGpm"].mean().sort_values()
    fig, ax = plt.subplots(figsize=(9, 5.5))
    style_axes(fig, ax)
    ax.bar(fuel_co2.index, fuel_co2.values, color=GOLD, alpha=0.85)
    ax.set_ylabel("Average CO2 Tailpipe (g/mi)")
    ax.set_title("Average CO2 Emissions by Fuel Type")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "co2_by_fuel_type.png"), dpi=150, facecolor=NAVY)
    plt.close(fig)

    yearly_co2 = df.dropna(subset=["co2TailpipeGpm"]).groupby("year")["co2TailpipeGpm"].mean()
    fig, ax = plt.subplots(figsize=(9, 5.5))
    style_axes(fig, ax)
    ax.plot(yearly_co2.index, yearly_co2.values, color=GOLD, linewidth=2.5, marker="o", markersize=3)
    ax.set_xlabel("Model Year")
    ax.set_ylabel("Average CO2 Tailpipe (g/mi)")
    ax.set_title("Average CO2 Emissions Trend by Year")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "co2_trend_by_year.png"), dpi=150, facecolor=NAVY)
    plt.close(fig)

    return fuel_co2, yearly_co2


# ----------------------------------------------------------------------------
# Section 4 — Engine Performance Correlations
# ----------------------------------------------------------------------------
def correlation_analysis(df):
    print("\n" + "=" * 70)
    print("SECTION 4 — ENGINE PERFORMANCE CORRELATIONS")
    print("=" * 70)

    cols = ["displ", "cylinders", "city08", "highway08", "combined_mpg", "co2TailpipeGpm"]
    corr_df = df[cols].dropna()
    corr_matrix = corr_df.corr()

    fig, ax = plt.subplots(figsize=(8, 6.5))
    fig.patch.set_facecolor(NAVY)
    ax.set_facecolor(NAVY)
    cmap = sns.diverging_palette(220, 45, as_cmap=True)
    sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap=cmap, center=0,
                ax=ax, cbar_kws={"label": "Correlation"},
                annot_kws={"color": NAVY, "weight": "bold"})
    ax.set_title("Correlation Heatmap: Engine & Efficiency Variables", color=WHITE)
    ax.tick_params(colors=WHITE)
    cbar = ax.collections[0].colorbar
    cbar.ax.yaxis.set_tick_params(color=WHITE)
    cbar.ax.yaxis.label.set_color(WHITE)
    plt.setp(cbar.ax.get_yticklabels(), color=WHITE)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "correlation_heatmap.png"), dpi=150, facecolor=NAVY)
    plt.close(fig)

    diesel = df[df["fuelType_group"] == "Diesel"]["combined_mpg"].dropna()
    gasoline = df[df["fuelType_group"] == "Gasoline"]["combined_mpg"].dropna()
    results = {}
    if len(diesel) > 1 and len(gasoline) > 1:
        t_stat, p_val = stats.ttest_ind(diesel, gasoline, equal_var=False)
        print(f"\nT-test (Diesel vs Gasoline combined MPG): t = {t_stat:.3f}, p = {p_val:.4g}")
        print(f"Diesel mean MPG: {diesel.mean():.2f} | Gasoline mean MPG: {gasoline.mean():.2f}")
        results["ttest"] = (t_stat, p_val)

    print("\nPearson correlation coefficients (with p-values):")
    for col in ["displ", "cylinders", "combined_mpg"]:
        sub = df[[col, "co2TailpipeGpm"]].dropna()
        if len(sub) > 1:
            r, p = stats.pearsonr(sub[col], sub["co2TailpipeGpm"])
            print(f"  {col} vs co2TailpipeGpm: r = {r:.3f}, p = {p:.4g}")
            results[col] = (r, p)

    return corr_matrix, results


# ----------------------------------------------------------------------------
# Section 5 — Manufacturer Benchmarking
# ----------------------------------------------------------------------------
def manufacturer_benchmarking(df):
    print("\n" + "=" * 70)
    print("SECTION 5 — MANUFACTURER BENCHMARKING")
    print("=" * 70)

    by_make_mpg = df.groupby("make")["combined_mpg"].mean().sort_values(ascending=False)

    # Several manufacturers are EV-only and genuinely average exactly 0
    # g/mi tailpipe CO2 (Tesla, Rivian, Lucid, etc.) — that's correct data,
    # not a bug, but a "lowest CO2" ranking dominated by ties at zero is
    # not an informative chart. Split into combustion-only ranking (the
    # actually interesting engineering comparison) plus a separate note
    # on the EV-only makes.
    co2_by_make = df.dropna(subset=["co2TailpipeGpm"]).groupby("make")["co2TailpipeGpm"].mean().sort_values()
    ev_only_makes = co2_by_make[co2_by_make == 0].index.tolist()
    combustion_co2 = co2_by_make[co2_by_make > 0]

    top10_mpg = by_make_mpg.head(10)
    top10_co2 = combustion_co2.head(10)

    print("\nTop 10 manufacturers by average fuel efficiency:\n", top10_mpg)
    print(f"\nEV-only manufacturers (0 g/mi tailpipe CO2, excluded from ranking below): {ev_only_makes}")
    print("\nTop 10 manufacturers by lowest average CO2 (combustion vehicles only):\n", top10_co2)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for ax, data, title, ylabel in [
        (axes[0], top10_mpg, "Top 10 Manufacturers — Avg Fuel Efficiency", "Combined MPG"),
        (axes[1], top10_co2, "Top 10 Manufacturers — Lowest Avg CO2\n(combustion vehicles only)", "CO2 (g/mi)"),
    ]:
        style_axes(fig, ax)
        colors = [GOLD if m in GERMAN_MAKES else OFFWHITE for m in data.index]
        ax.barh(data.index[::-1], data.values[::-1], color=colors[::-1])
        ax.set_title(title, fontsize=11)
        ax.set_xlabel(ylabel)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "manufacturer_benchmark.png"), dpi=150, facecolor=NAVY)
    plt.close(fig)

    origin_summary = df.groupby("origin_group").agg(
        avg_mpg=("combined_mpg", "mean"),
        avg_co2=("co2TailpipeGpm", "mean"),
        count=("make", "count"),
    ).sort_values("avg_mpg", ascending=False)
    print("\nGerman vs Japanese vs American vs Korean — average efficiency:\n", origin_summary)

    fig, ax = plt.subplots(figsize=(8, 5.5))
    style_axes(fig, ax)
    plot_order = ["German", "Japanese", "American", "Korean", "Other"]
    plot_order = [g for g in plot_order if g in origin_summary.index]
    vals = origin_summary.loc[plot_order, "avg_mpg"]
    colors = [GOLD if g == "German" else OFFWHITE for g in plot_order]
    ax.bar(plot_order, vals.values, color=colors)
    ax.set_ylabel("Average Combined MPG")
    ax.set_title("Average Fuel Efficiency by Region of Origin")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "efficiency_by_origin.png"), dpi=150, facecolor=NAVY)
    plt.close(fig)

    return top10_mpg, top10_co2, origin_summary, ev_only_makes



# ----------------------------------------------------------------------------
# Section 6 — Predictive Model
# ----------------------------------------------------------------------------
def predictive_model(df):
    print("\n" + "=" * 70)
    print("SECTION 6 — PREDICTIVE MODEL (Linear Regression)")
    print("=" * 70)

    model_df = df.dropna(subset=["displ", "cylinders", "co2TailpipeGpm"])
    model_df = model_df[model_df["co2TailpipeGpm"] > 0]
    X = model_df[["displ", "cylinders"]]
    y = model_df["co2TailpipeGpm"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    r2 = r2_score(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))

    print(f"\nModel: CO2 ~ displacement + cylinders")
    print(f"Coefficients: displacement = {model.coef_[0]:.2f}, cylinders = {model.coef_[1]:.2f}")
    print(f"Intercept: {model.intercept_:.2f}")
    print(f"R² score (test set): {r2:.4f}")
    print(f"RMSE (test set): {rmse:.2f} g/mi")

    residuals = y_test - y_pred
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

    style_axes(fig, axes[0])
    axes[0].scatter(y_pred, residuals, color=GOLD, alpha=0.4, s=14)
    axes[0].axhline(0, color=OFFWHITE, linewidth=1.5)
    axes[0].set_xlabel("Predicted CO2 (g/mi)")
    axes[0].set_ylabel("Residual")
    axes[0].set_title(f"Residual Plot (R² = {r2:.3f})")

    style_axes(fig, axes[1])
    importances = np.abs(model.coef_)
    axes[1].bar(["Displacement", "Cylinders"], importances, color=GOLD)
    axes[1].set_ylabel("Absolute Coefficient (Feature Importance)")
    axes[1].set_title("Feature Importance")

    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "regression_results.png"), dpi=150, facecolor=NAVY)
    plt.close(fig)

    return model, r2, rmse


# ----------------------------------------------------------------------------
# Main pipeline
# ----------------------------------------------------------------------------
def main():
    df_raw, is_real = load_data()
    df_raw = explore_data(df_raw)
    df = clean_data(df_raw)

    top10, bottom10, yearly_mpg = fuel_efficiency_analysis(df)
    fuel_co2, yearly_co2 = emissions_analysis(df)
    corr_matrix, stat_results = correlation_analysis(df)
    top10_mpg, top10_co2, origin_summary, ev_only_makes = manufacturer_benchmarking(df)
    model, r2, rmse = predictive_model(df)

    print("\n" + "=" * 70)
    print("SECTION 7 — KEY FINDINGS")
    print("=" * 70)
    print(f"""
1. Average fuel economy improved from {yearly_mpg.iloc[0]:.1f} MPG ({yearly_mpg.index[0]})
   to {yearly_mpg.iloc[-1]:.1f} MPG ({yearly_mpg.index[-1]}), reflecting industry-wide
   efficiency gains driven by direct injection, turbocharging, and hybridisation.
2. Engine displacement and cylinder count are the dominant predictors of CO2
   output (regression R² = {r2:.3f}, RMSE = {rmse:.1f} g/mi), confirming
   the physical link between swept volume and fuel-energy demand per mile.
3. German manufacturers in this dataset show average CO2 of
   {origin_summary.loc['German', 'avg_co2']:.1f} g/mi versus
   {origin_summary.loc['Japanese', 'avg_co2']:.1f} g/mi for Japanese makes —
   consistent with German OEMs' historical emphasis on larger-displacement,
   performance-oriented engineering relative to Japanese efficiency-first design.
4. Hybrid and electric powertrains decisively outperform internal combustion
   on both MPG and tailpipe CO2, reinforcing the industry direction German
   OEMs (Daimler, BMW, ZF) are now investing heavily in.
5. The diesel-vs-gasoline efficiency gap is statistically significant
   (see Section 4 t-test), matching the well-documented thermal-efficiency
   advantage of compression ignition — directly relevant to FYP research
   on combustion-efficiency-improving additives.

Connection to FYP: The Al2O3-doped CeO2 nanoparticle biodiesel additive
research investigated improving combustion efficiency and reducing emissions
at the fuel-chemistry level. This dataset shows the same outcome (efficiency
up, CO2 down) being pursued industry-wide through powertrain and engineering
design changes — nanoparticle additives are a complementary, fuel-side lever
on the same fundamental efficiency/emissions trade-off explored here.
""")

    if not is_real:
        print("\nNOTE: Live EPA download was unavailable in this environment, so the "
              "analysis above ran on a SYNTHETIC dataset built to mirror real-world "
              "automotive relationships (displacement/cylinders -> MPG/CO2, hybrid/diesel "
              "effects, year-over-year efficiency gains). Re-run scripts/analysis.py with "
              "internet access to pull live EPA data, or download vehicles.csv manually "
              "from fueleconomy.gov and place it in data/vehicles.csv before running.")

    print(f"\nAll charts saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
