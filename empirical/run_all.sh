#!/usr/bin/env bash
# Rebuilds every number and figure from the public data. Results go to ./output.
# A full run takes a few hours on a laptop, most of it for the held-out tests (14_holdout.py runs six times).
# Needs a Census API key in CENSUS_API_KEY or ~/.census_api_key (used by 12_acs.py, 17_hazard_geography.py --build-hu00
# and 23_capacity_check.py). The browser step (browser/hazard_geography.js) isn't rerun here; its result is in data/.
set -euo pipefail
cd "$(dirname "$0")"

# --- data
python3 00_download.py          # raw files from irs.gov and census.gov (checksums in raw/MANIFEST.txt)
python3 00_build_data.py        # county and metro tables in data/, checked against hand-extracted files in data/legacy/
python3 12_acs.py               # American Community Survey county housing tables

# --- Hurricane Katrina: network model
python3 01_describe_data.py     # summary of the Katrina data and the data figure
python3 02_gravity.py           # gravity model for the flows the IRS hides
python3 03_calibrate.py         # onward-migration check, then fit housing, leaving/return/settling and host building
python3 04_validate.py          # compare with data the model wasn't fitted to
python3 05_uncertainty.py       # how uncertain the fitted values and predictions are
python3 06_sensitivity.py       # rerun with other analysis choices (output/sensitivity/)
python3 07_simulations.py       # what makes a disaster worse, every metro struck in turn
python3 08_campfire.py          # Camp Fire 2018 with the Katrina rates, no refitting

# --- other disasters: county model
python3 10_events.py            # ten counties with Census housing: occupancy thresholds
python3 13_acs_panel.py         # 43 county-disaster pairs listed in advance, with ACS housing
python3 23_capacity_check.py    # threshold with Census vs ACS housing; intervals for the threshold

# --- prediction test (leave one disaster out)
python3 14_holdout.py           # main run (21 counties, 14 disasters)
for v in "HOLDOUT_TAU=0.05 HOLDOUT_TAG=_tau005" "HOLDOUT_TAU=0.2 HOLDOUT_TAG=_tau02" \
         "HOLDOUT_MIN_LOSS=0.03 HOLDOUT_TAG=_loss3" "HOLDOUT_MIN_LOSS=0.05 HOLDOUT_TAG=_loss5" \
         "HOLDOUT_ACSCAP=1 HOLDOUT_TAG=_acscap"; do
  env $v python3 14_holdout.py  # sensitivity runs
done
python3 20_holdout_uncertainty.py  # bootstrap over disasters, tests, summary of the sensitivity runs
python3 24_baseline.py          # simple statistical forecasts in the same test
python3 26_pred_intervals.py    # prediction intervals and how often they contain the data
python3 27_early_damage.py      # prediction from the first housing-loss estimate only
python3 28_reduction_check.py   # how close the county model is to the network model; IRS coverage

# --- extra checks
python3 16_damage_geography.py  # FEMA registrations by ZIP code vs the threshold
python3 17_hazard_geography.py  # flood and surge maps vs the threshold
python3 18_holdout_geo.py       # prediction test with the threshold taken from the hazard maps
python3 21_fema_mechanism.py    # FEMA hotel and rental records vs the threshold
python3 22_pulse.py             # Household Pulse Survey displacement vs housing loss
python3 25_destinations.py      # where people went after the other disasters (IRS county flows)

# --- figures
python3 05_figures.py           # fig_calibration, fig_events, fig_panel, fig_simulations, fig_campfire
python3 09_map.py               # fig_map
python3 11_schematic.py         # fig_schematic
python3 15_holdout_fig.py       # fig_holdout
python3 19_hazard_fig.py        # fig_hazard

python3 -m pytest -q tests      # model tests
