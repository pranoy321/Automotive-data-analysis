# Automotive Performance & Emissions Data Analysis
## By Pranoy P Jyothiraj | Mechanical Engineering Graduate | Chennai

### Overview
Exploratory data analysis of vehicle fuel economy and emissions data —
covering fuel efficiency trends, CO2 emissions, manufacturer benchmarking,
and a predictive regression model for vehicle CO2 output. Built using the
real EPA Fuel Economy dataset (fueleconomy.gov, public domain), covering
**49,995 vehicles from 1984–2027**.

### Key Findings
1. Average fuel economy improved from ~20 MPG (1984) to ~42 MPG (2027),
   reflecting industry-wide efficiency gains from direct injection,
   turbocharging, and hybridisation.
2. Engine displacement and cylinder count are the strongest predictors of
   CO2 output (regression R² ≈ 0.62, RMSE ≈ 74.7 g/mi), confirming the
   physical link between swept volume and fuel-energy demand.
3. German manufacturers in this dataset average ~418 g/mi CO2 vs ~398 g/mi
   for Japanese makes — consistent with German OEMs' historical emphasis
   on larger-displacement, performance-oriented engineering relative to
   Japanese efficiency-first design.
4. Hybrid and electric powertrains decisively outperform internal combustion
   on both MPG and CO2 — the direction the industry (including German OEMs)
   is now investing in heavily.
5. The diesel-vs-gasoline efficiency gap is statistically significant
   (t-test, p < 0.001), matching documented compression-ignition thermal
   efficiency advantages.

**Note:** the very top manufacturers by MPG/lowest CO2 are dominated by
EV-only and niche EV brands (Tesla, Lucid, Rivian, etc.) since electric
vehicles have near-zero tailpipe CO2 by definition — see `manufacturer_benchmark.png`.

### Connection to FYP Research
The final-year project investigated Al₂O₃-doped CeO₂ nanoparticles as a
biodiesel additive in CI engines — a fuel-chemistry-level lever on combustion
efficiency and emissions. This analysis shows the same outcome (efficiency
up, CO2 down) being pursued industry-wide through powertrain and engineering
design changes, framing nanoparticle additives as a complementary, fuel-side
lever on the same efficiency/emissions trade-off.

### Tools Used
Python, Pandas, NumPy, Matplotlib, Seaborn, SciPy, Scikit-learn, Jupyter

### Project Structure
```
automotive-data-analysis/
├── README.md
├── requirements.txt
├── data/
│   └── vehicles.csv          (EPA Fuel Economy data)
├── notebooks/
│   └── automotive_analysis.ipynb
├── scripts/
│   └── analysis.py           (standalone script version, same logic as notebook)
└── outputs/
    └── (12 charts saved here as PNG, navy/gold themed)
```

### How to Run
```bash
pip install -r requirements.txt

# Option A — Jupyter Notebook (recommended, renders charts inline)
jupyter notebook notebooks/automotive_analysis.ipynb

# Option B — standalone script (prints all stats, saves charts to outputs/)
python scripts/analysis.py
```

If `data/vehicles.csv` isn't present, the notebook/script will try to
download the live EPA dataset automatically. If that fails (EPA blocks
download from some networks), it falls back to a synthetic dataset with
the same schema — every cell still runs, but a printed `is_real_data`
flag will say `False` so you know to swap in real data before citing
numbers anywhere external. To get real data manually: download the
"Vehicles" CSV from https://www.fueleconomy.gov/feg/download.shtml and
place it at `data/vehicles.csv`.

### Charts Generated
1. `mpg_distribution.png` — City vs highway MPG distribution
2. `fuel_efficiency_by_type.png` — Efficiency by fuel type (box plot)
3. `efficiency_trend_by_year.png` — Average MPG trend over time
4. `co2_distribution.png` — CO2 emissions histogram
5. `co2_vs_displacement.png` — CO2 vs engine displacement (regression)
6. `co2_by_cylinders.png` — CO2 by cylinder count (box plot)
7. `co2_by_fuel_type.png` — Average CO2 by fuel type
8. `co2_trend_by_year.png` — Average CO2 trend over time
9. `correlation_heatmap.png` — Correlation matrix of engine/efficiency variables
10. `manufacturer_benchmark.png` — Top 10 manufacturers by MPG and CO2
11. `efficiency_by_origin.png` — German vs Japanese vs American vs Korean efficiency
12. `regression_results.png` — Residual plot + feature importance

All charts use a navy (#0D1B3E) / gold (#C9A84C) colour scheme matching the
portfolio at pranoy321.github.io.

### Dataset
EPA Fuel Economy Data — public domain, fueleconomy.gov.

### Connect
- Portfolio: [pranoy321.github.io](https://pranoy321.github.io)
- LinkedIn: [linkedin.com/in/pjpranoy](https://linkedin.com/in/pjpranoy)
- Email: pranoypjoff@gmail.com
