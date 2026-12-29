# Rating curve and discharge reconstruction

Stage-discharge rating curve for the Devghat gauge (Gandaki/Narayani River, Nepal). Fits Q = a (H - h0)^b on the period where daily discharge and water level overlap, then applies it to the water-level record after the discharge record ends (20 Nov 2024) to reconstruct daily discharge.

Part of the M.S. thesis on a SWOT-based virtual river gauging station on the Narayani (Gandaki) River at Devghat, Nepal.

## Scripts

| Script | What it does | Main outputs |
|---|---|---|
| `rating_curve.py` | Loads automatic-station and manual staff-gauge stage plus daily discharge, builds daily-mean stage, fits the power-law rating curve with train/test split, k-fold cross-validation and bootstrap bands, flags outliers, and reconstructs discharge after the measured record. | figures (PNG, 300 dpi), fitted parameters, validation statistics, predicted discharge (CSV/XLSX), text report |

## Data

Three tables in `THESIS_DATA_DIR` (names are set at the top of the script):

| File | Content |
|---|---|
| `Water Level From Automatic Station .csv` | AWLR stage, 5-min or hourly |
| `Waterlevelfrom_manual_station.csv` | staff-gauge readings (08:00, 12:00, 16:00) |
| `Daily_Discharge.csv` | daily discharge (m3/s) up to 20 Nov 2024 |


## Setup

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

Python 3.10 or newer. Set `THESIS_DATA_DIR` to the folder that holds the input data
(default `./data`) and `THESIS_OUTPUT_DIR` where results are written (default `./outputs`).

## Usage

```bash
python rating_curve.py
```
Settings (stage source, outlier rule, train fraction, bootstrap size) are in the `USER SETTINGS` block at the top of the script. Figures go to `outputs/figures`, tables and the report to `outputs/results`.

## Author

Bijaya Adhikari, M.S. Geography and Anthropology, Louisiana State University.
