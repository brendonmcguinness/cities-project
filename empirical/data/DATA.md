# Data

Every file here is rebuilt from the official downloads by `00_download.py` (which saves the raw files and their
SHA-256 checksums in `raw/MANIFEST.txt`) and `00_build_data.py`. At the end of the build, the New Orleans flows
(2004-05 to 2007-08, both directions) and the metro populations are compared with files I extracted by hand earlier
(`legacy/`). The build stops if any number differs.

## Files

| File | Built from | What's in it |
|---|---|---|
| `counties.psv` | Census intercensal population and housing estimates, 2000-2010; 2010 Gazetteer | population and housing units on 1 July 2000-2009, and coordinates, for every US county |
| `metros.psv` | the above + Census 2009 metro file | 366 metro areas: population and housing (added up from counties), population-weighted centre, and births minus deaths and migration, 2001-2009 (years ending 30 June) |
| `county_metro.psv` | Census 2009 metro definitions | which metro each county belongs to |
| `irs_county_flows.psv.gz` | IRS county-to-county migration, filing years 2003-04 to 2007-08 | every flow the IRS reports (about 80,000 county pairs a year): tax returns and exemptions |
| `irs_county_totals.psv` | IRS summary rows | total moves out of and into each county, including the small flows the IRS hides |
| `irs_nola_totals.psv` | IRS summary rows | the same totals for the New Orleans metro |
| `acs_county.psv` | American Community Survey 1-year tables (`12_acs.py`) | housing units, vacancy, household size and population for counties with 65,000+ residents |
| `hazard_geography.json` | browser run of `browser/hazard_geography.js` | share of each struck county's housing outside flood, surge and levee zones, and above 3 m |

The Camp Fire script (`08_campfire.py`) and the scripts for the other disasters read their raw files directly: newer IRS
county flows (csv) and the Census Vintage 2020 and 2025 county estimates.

## Where each number in the model comes from

| In the model | From | Code |
|---|---|---|
| starting capacity of each metro | its population on 1 July 2005 | `model.py` |
| natural increase r | births minus deaths, 2002-05 | `model.py` |
| links W | average metro-to-metro IRS flow in 2003-04 and 2004-05; hidden flows filled with the gravity model, capped at the hiding threshold | `model.py`, `02_gravity.py` |
| housing loss and rebuilding (d_0, d_inf, rho_s) | New Orleans housing units 2006-09, relative to the 2001-05 trend | `calib.py`, step A |
| leaving, return, settling (S_s, kappa, lam) | New Orleans population 2006-09 relative to trend, and the IRS timing of the extra departures | step B |
| host building speed rho_h | housing built above trend in the 10 metros that took the most evacuees, 2006-07 | step C |
| no host-to-host coupling | IRS flows between hosts show no onward moves | `03_calibrate.py` |
| checks (not fitted) | IRS destinations 2005-06, return origins and timing 2006-08, Census migration and crowding in hosts, Camp Fire | `04_validate.py`, `08_campfire.py` |

## Things to keep in mind

- The IRS only sees people who file taxes and their dependants. People who don't file, who were more likely to be poor
  and so more common among Katrina evacuees, are missing.
- The IRS hides flows below 10 returns (20 from 2013-14). Only 31-32% of normal New Orleans out-migration has a
  destination county (71% in 2005-06, when the flows were large).
- An IRS filing year compares addresses on returns filed in two springs in a row, so "2005-06" is roughly April 2005 to
  April 2006.
- Census population and housing estimates are themselves modelled, and the post-Katrina housing figures for the struck
  parishes are special estimates. The births, deaths and migration figures are from the 2009 release, not revised after
  the 2010 Census.
- Rita (September 2005) also hit Beaumont and Lake Charles, and Katrina hit the Mississippi coast. Those metros are left
  out of the host-side targets and checks.
- Extra flows and growth are measured against 2001-05 (or 2003-05) levels. The Sunbelt migration boom of the mid-2000s
  affects the host side: Phoenix, for example, shows up among the biggest gainers in 2005-06.
