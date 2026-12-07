# Explanation method, limitations and validation (one page)

**Goal.** Tell a non-technical operator *why* the selected model forecasts what it does, in rentals, in plain words,
without using anything the operator would not know at midnight.

## Method
1. **Typical comparable day.** For the chosen day, take each input's median over the same weekday in the previous 52 weeks,
   hour by hour. The model's own forecast for that row is "a typical Tuesday at 5 pm".
2. **Four reasons.** Inputs are grouped as: day type (holiday / working day), time of year (month and typical temperature),
   recent demand (rentals 1 to 4 weeks back, yesterday's average) and expected weather (yesterday's conditions).
3. **Ask the model.** For each hour we run the *selected model* on all 16 combinations of "reason = typical" or
   "reason = today" and compute exact Shapley values for the four reasons. This gives
   `forecast = typical + day type + season + recent demand + weather`, to rounding error, in rentals.
   The same code works for any model, including the baseline.
4. **Words.** Numbers, signs and rankings come from step 3. Only the sentence templates are hand-written, and a reason is only cited
   if it is worth at least 8 rentals or 5% of that hour's forecast. Peak-hour text also states how busy that hour normally is
   (from the model's forecast for the typical row). The "does not take into account" line is found by testing the model
   (making a reason very different and checking whether the forecast moves), not assumed from its name.
5. **Honest uncertainty.** A confidence level (High / Medium / Low) is set from facts about the past: public holiday or
   year-end period, a holiday last week, rain or snow, or an unusually cold, warm or windy previous day. Each flag says how rarely the
   model saw such days. A separate note quantifies the weather risk by asking the model what a cold, wet day would do.

## Limitations
- The weather is a guess (yesterday's), not a forecast. If a real forecast is available, replacing that input is a one-line change.
- Four coarse reasons overlap (season and recent demand carry similar information), so credit is shared between them.
- "Typical day" is a definition we chose; a different reference gives different sizes, though the story is usually the same.
- Holidays are rare (about 20 days in training). The model can be badly wrong on them, and the tool says so instead of hiding it.
- Sentences are templated, so wording is repetitive; sizes are rounded and are about the model, not guaranteed truths about the world.
- No station-level information, so recommendations are city-wide timing advice.

## Validation (`python -m src.validate`, results in `outputs/validation_*`)
- **A. No leakage:** blank all rentals and weather from the forecast day onward, rebuild inputs and text. Identical for all 28 days.
- **B. Adds up:** typical + four reasons equals the forecast (error about 1e-13 rentals).
- **C. Cited reasons are real:** switch only a cited reason back to "typical" and re-run the model. Report how often the forecast moves
  in the claimed direction and the median gap between claimed and actual size (interaction effects explain the gap).
- **D. What-if:** colder, rain, and holiday-on-a-working-day scenarios move the model the expected way; the baseline does not move for weather,
  matching its explanation.
- **E. Plain language:** automatic search finds no internal feature names in any operator-facing text.
- The app also lets you change temperature, conditions or holiday status for the selected day and watch the forecast respond.

*Fill in the real numbers from your run in the demo video and here.*
