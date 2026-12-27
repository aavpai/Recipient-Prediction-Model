# Seva: Orange County economic indicator backtest (2026-12-25)
Operational experiment; no deployed model change. Separately downloaded public aggregate sources; no poverty-project restricted data or individual household data in this archive.

## Sources
- CDSS CalFresh Dashboard, updated 2026-12-09: https://www.cdss.ca.gov/inforesources/data-portal/research-and-data/calfresh-data-dashboard
- Dashboard raw workbook: https://www.cdss.ca.gov/Portals/9/Additional-Resources/Research-and-Data/DSSDS/Master%20data%20PUBLIC%20ACCESSIBLE.xlsx
- CDSS CF256 and DFA256: https://www.cdss.ca.gov/inforesources/research-and-data/calfresh-data-tables/dfa256
- CDSS CF18: https://cdss.ca.gov/inforesources/data-portal/research-and-data/calfresh-data-tables/cf-18
- Annual food insecurity (Feeding America Map the Meal Gap), 2021 rate from July 13 2023 Stacker, 2022 from UCI Health 2025 CHNA, 2023 from the public map, 2024 from NIH HDPulse:
  https://stacker.com/stories/california/orange-county-ca/food-insecurity-rates-orange-county-ca
  https://www.ucihealth.org/-/media/files/pdf/about/2025_ucih-fv_pl_or_chna-report_fnl.pdf#page=34
  https://map.feedingamerica.org/county/2023/overall/california/county/orange
  https://hdpulse.nimhd.nih.gov/data-portal/physical/table?demo=03003&demo_options=foodenvironment_1&displayfont=default&displayfont_options=displayfont_1&physicaltopic=030&physicaltopic_options=physical_2&race=00&race_options=race_1_all&sex=0&sex_options=sexboth_1&statefips=06&statefips_options=area_states
  Annual release dates https://www.feedingamerica.org/about-us/press-room/Map-the-Meal-Gap-2024 ; https://www.feedingamerica.org/about-us/press-room/Map-the-Meal-Gap-2025 ; https://www.feedingamerica.org/publications/food-insecurity-report-briefs-1
  2021/22/23/24 rates: 8.4%, 10.4%, 11.6%, 12.2%; availability assigned from public source/release dates, not observation year.

## Data dictionary
orange_monthly_economics.csv: report month, CalFresh household and person counts, total benefit issuance dollars, applications received, unemployment fraction, churn proxy (CF18 cases not renewed but eligible on next-month new application / scheduled renewals), and corresponding publication dates. Missing unreleased data is blank, not zero. Additional 2022–2023 benefit values filled from DFA256 official report tables. 59 monthly rows January 2022–November 2026; latest usable CalFresh values October 2026. Current-vintage data may differ from contemporaneously published preliminary estimates. Application availability includes conservative use of dashboard's county-validation comments where the update specifies the household month but omits explicit application text; Orange missing notes excluded. No true point-in-time vintage archive, so the retrospective tests are approximate. Report CF18 releases often very delayed.
orange_food_insecurity_annual.csv: rates in percentage points and approximate earliest availability.
economic_indicators_metrics.csv: 72 candidate/control columns across 4 evaluation periods and two release date rules. Models with _no_change are exact matching controls, direct_refit is the direct Ridge active baseline, incumbent is existing contextual blend, dynamic_original is dynamic household state experimental blend. resid_ prefixes: prior out-of-sample error correction (fixed ridge with shrinkage), all other economic candidate prefixes: new features enter a fixed Ridge direct branch, then the same pre-existing 50/50 ensemble and prior-only position bias are recomputed. direct_ entries are standalone direct branch.
For all combinations, redundancy reduced by using households, 3-month household change, benefit per household, applications, churn, unemployment; all_combined also includes annual prevalence.

## Evaluation
80 confirmed drives; evaluation 22 drives in 2025 and 24 in 2026 (46 total). Each drive trained only on earlier drives; all source publication dates strictly precede the forecasted drive. Additional 30-day release buffer is a sensitivity check, not an optimized lag. Standalone and ensemble direct model controls reproduced prior baseline; no candidate scored <30 for all 2026 drives or pooled. Best nominal 2026 score 30.142 (direct_all_combined with +30 day buffer), 2025 42.745. Best pooled nominal score 30.293 (dynamic_unemployment with +30 day buffer), 2026 32.418. Multiple experiments and previously used evaluation years: exploratory, not independent confirmation. Do not deploy on this evidence.

## Reproduction
prepare_economics.py expects official workbooks in the external directory selected by SEVA_ECONOMIC_SOURCE_DIR (default ../private_data/economic_sources) using the names shown in the code; run_economic_backtest.py expects the local existing Seva source and private intermediate data from the earlier dynamic-household experiment. No individual data, drive-level forecasts, or restricted poverty research files included.
