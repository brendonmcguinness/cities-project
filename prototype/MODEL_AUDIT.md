# Checking the code (November 2026)

Before building on the summer-school model, I checked whether its code behaves the way a model like this should. I
checked the two-city and network versions in this folder (`src/katrina_atlanta_metapop.py`,
`network/network_metapop.py`), and afterwards the new model in `../empirical/model.py`. The code behind the report's
52-metro results isn't in the repository, so I couldn't check that part directly.

To rerun the checks:

```bash
cd empirical
python3 tests/audit_original.py       # summer-school model
python3 -m pytest -q tests            # new model (13 tests)
```

## Summer-school model

What works:

- Migration conserves people: with births and deaths switched off, the total doesn't change (to about 1e-16).
- The integration is fine, including the way the shock is applied between two runs of the solver.

What doesn't:

- **No disaster still changes things.** Host cities start building at the time of the shock whatever happens. So even
  with no disaster, the toy network grows by 22% and unaffected cities temporarily lose people to the cities that build.
- **The struck city keeps emptying.** Because hosts build spare housing regardless of demand, people keep being pulled
  out of the struck city. With the report's settings (45% capacity loss, hosts building to 1.3 times their size,
  u = 4, r = 3e-4), New Orleans falls to 0.44 of its size and ends below even its reduced capacity. This is probably
  where the report's "long-run loss of 55.5%" for a 45% shock comes from.
- **The total population grows after a disaster.** It ends about 21% higher than before, because births fill the new
  host housing. In the report's Figure 2, the hosts gain about 0.96 million while New Orleans loses about 0.67 million.
- **Results depend on the population units.** The building rate u is in absolute units, so switching from units of
  100,000 to 10,000 people changes New Orleans' path (0.44 vs 0.50 of its size at t = 120), and big cities build
  relatively more slowly than small ones.
- **Coupling isn't comparable between networks.** Every link is divided by the single strongest link, so adding one
  small suburb next to Houston halves New Orleans' total coupling. Comparing severity across networks at the same m0
  (the report's Figure 3) mixes this effect in.
- **Distances are in degrees** of latitude and longitude rather than kilometres, which is off by 10-30% depending on
  direction and latitude.
- **Severity can't be measured.** It's defined as people lost through the logistic term, which depends on the growth
  rate r (about 1% a year) and isn't something any data record.

So the report's simulation results (Figures 2-4 and the -0.73 scaling with centrality) would need to be rerun with host
building tied to demand, a building rate relative to city size, and real distances. The new model does all three.

## New model (`../empirical/model.py`)

All 13 tests in `empirical/tests/test_model.py` pass. They check that:

- migration conserves people, with either return mechanism (with births and deaths off, the total changes by about
  1e-15), and the county model neither creates nor loses anyone (residents + displaced + settled = 1);
- no disaster gives no change at all;
- populations, capacities and the displaced never go negative, and the displaced never outnumber those who left;
- the struck city's population change equals what arrived minus what left, and its capacity follows the fitted curve;
- with two cities, no rebuilding and the old return rule, it reproduces the summer-school code to 1e-5;
- making the solver 1000 times stricter changes results by less than 1e-4;
- in the limit where connections are the bottleneck, severity matches the formula r x delta / S_s within 50%, for
  S_s = 1, 4 and 16.

One known limitation: housing that hosts build for evacuees is never taken away again. The effect is small and slow
(+0.04% of total population over 50 years).
