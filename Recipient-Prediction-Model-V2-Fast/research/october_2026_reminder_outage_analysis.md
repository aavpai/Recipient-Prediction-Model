# October 24, 2026: Reminder outage and attendance

## Research question

Did the reported failure of Seva's usual recipient messaging system on the day before the October 24, 2026 distribution contribute to lower attendance?

The user reports that the messaging system was down, so the usual reminder could not be sent. This is recorded as an operational event, not as a proven causal effect.

## October second-drive comparison

Counts are deduplicated recipient households by Guest ID and distribution date. "First observed" means first seen in the available export, not necessarily first-ever attendance at Seva.

| Date | Returning recipients | First observed | Total |
|---|---:|---:|---:|
| 2023-10-21 | 326 | 115 | 441 |
| 2024-10-26 | 395 | 79 | 474 |
| 2025-10-25 | 394 | 46 | 440 |
| 2026-10-24 | 247 | 49 | 296 |

Between the 2025 and 2026 October second drives, total attendance fell by 144 households. Returning attendance fell by 147, while first-observed attendance increased by 3. Thus, the observed decline is concentrated among previously observed recipients, not the first-observed cohort.

The frozen returning-recipient model forecast approximately 382 returning households for October 24 and observed 247, an overprediction of approximately 135. This forecast error is descriptive and is not an estimate of the reminder outage's causal effect.

## Recipient-cohort comparisons

### Recipients active in the prior 180 days

| Drive | Returned / active prior-180-day recipients | Return rate |
|---|---:|---:|
| 2024-10-26 | 369 / 1,984 | 18.6% |
| 2025-10-25 | 353 / 1,910 | 18.5% |
| 2026-10-24 | 231 / 1,811 | 12.8% |

The 2026 rate is approximately 5.8 percentage points below the pooled 2024–2025 rate (722 / 3,894 = 18.5%). Applying that historical rate to the 2026 active cohort would imply approximately 336 returns, about 105 more than observed. This is a descriptive benchmark, not a causal estimate.

### Recipients who attended the immediately preceding core drive

| October second drive | Returned from previous-drive cohort | Return rate |
|---|---:|---:|
| 2023-10-21 | 201 / 418 | 48.1% |
| 2024-10-26 | 200 / 437 | 45.8% |
| 2025-10-25 | 206 / 403 | 51.1% |
| 2026-10-24 | 143 / 389 | 36.8% |

The 2026 return rate is approximately 11.5 percentage points below the pooled 2024–2025 rate (406 / 840 = 48.3%). Applying that benchmark to 389 previous-drive attendees implies approximately 188 returns, about 45 more than observed.

The prior-drive cohort overlaps with the active-180-day cohort; these shortfalls must not be added.

## Interpretation

The pattern is consistent with the hypothesis that reminders materially affect realized attendance among established recipients. In particular:

- First-observed attendance was 49 in 2026, close to 46 in 2025.
- Return rates among recently active recipients and previous-drive attendees were materially lower in 2026.
- The user reports that the usual reminder was not sent because of a messaging-system outage.

This is a useful natural-experiment-style observation, but one outage cannot establish causality or identify the share of recipients who rely on reminders. Other differences between drives may also contribute.

## Modeling treatment

The event is recorded in `config/operational_events.csv` with `reminder_status=not_sent` and `communications_outage=1`.

The event flag is attached to backtest outputs for error stratification. It is **not currently a model predictor**. A single outage is insufficient to estimate a stable reminder effect; treating 7,000 recipient-drive rows from one drive as independent outage observations would exaggerate the effective sample size.

## Data to collect prospectively

For every future distribution, record aggregate operational messaging metrics:

- number of recipients eligible for a reminder;
- number queued and sent;
- delivery confirmations, failures and bounces where available;
- time the message was sent;
- whether the messaging system experienced an outage or delay.

If recipient-level linkage is necessary for research, use Guest ID or a protected pseudonymous key in the secured database only. Do not place phone numbers, message contents, or recipient-level delivery records in GitHub.

Once multiple drives have reliable reminder data, evaluate the reminder effect with chronological holdouts and drive-level uncertainty. Until then, use the outage as an annotated anomaly and sensitivity case, not a learned adjustment.
