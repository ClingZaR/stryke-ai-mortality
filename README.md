# STRYKE-AI

**Research prototype. Not for clinical use. It gives no treatment advice.**

Code for the paper "STRYKE-AI: Stroke Mortality Prediction in a Predominantly Young Adult Cohort with Limited Clinical Data" by Omar F. Nabulsi, Hamza Luai, Mahaz Khan, Sohail Abbas, Manar Abu Talib, Manar Abusirdaneh, Hiba Jawdat Barqawi and Eman Abu-Gharbieh.

## What we found
- The data are the published stroke cohort of mostly young adults from one hospital (Siddiq et al., PLoS One 2026): 417 patients, 52 deaths in hospital. Age was not used in the main models, because the recorded ages do not agree with the source study (see the supplement).
- Stroke type alone had an AUC of 0.60 (0.52 to 0.69) in repeated nested cross-validation, and ridge regression with eight routine variables 0.68 (0.61 to 0.75).
- Sixteen further combinations of model and predictors, including Firth regression, random forest, XGBoost, CatBoost, TabPFN v2 and TabICLv2, reached 0.67 to 0.72. None was shown to beat ridge once all 21 comparisons were allowed for (largest gain 0.045, simultaneous interval -0.058 to 0.147).
- Trained on 2016 to 2020 and tested on 2021 onwards (167 patients, 19 deaths), ridge had an AUC of 0.65 (0.51 to 0.79) and random forest 0.76 (0.64 to 0.86). The flexible models had higher AUCs here, but on only 19 deaths.
- SMOTE and class weights did not help and made the predicted risks far too high.
- In 19,435 patients of the International Stroke Trial (1,781 deaths within 14 days), ridge regression with recorded severity (consciousness, neurological deficits and stroke syndrome) had an AUC of 0.81 (0.78 to 0.83) in countries not used for training, and 0.66 without it. Training on 50 deaths with severity (0.77) beat 800 deaths without it (0.67).
- Three methods did not give reliable predictions of individual benefit from aspirin or heparin.
- The data have no measure of stroke severity.

An earlier version of this analysis used age and is replaced; its scripts (01 to 26) are kept because the trial analyses and several checks still come from them.

The supplement (`supplement.pdf`) has the full methods, results and the TRIPOD+AI checklist.

## What is here
| Folder | Content |
|---|---|
| `code/rebuild/` | The analysis behind the paper. Run the scripts in number order |

## Running it
1. Use Python 3.12 and install `code/rebuild/requirements.txt`.
2. Put the data files in this folder, next to `code`. The hospital data cannot be shared and must never be committed. The trial data are public (Sandercock et al., Trials 2011).
3. Hospital analysis without age (the paper): `27_no_age_main.py run source`, `run source resamp`, `run main`, `tabpfn source`, `tabicl source`, `report source`, `report main`; then `28_temporal.py run`, `29_source_match.py`, `30_noage_curves.py`, `31_final_noage.py`, `32_review_checks.py run`, `33_last_checks.py run`, `34_age_check.py`. TabPFN and TabICL run with the network blocked; download their weights first with synthetic data. `27_no_age_main.py quick` runs a short test.
4. Trial analyses: `04_ist.py`, `14_ist_checks.py`, `20_ist_mortality.py A B C`, `22_check_the_checks.py S`, `24_alternative.py run 398 50`. Then `06_describe.py`, `08_figures.py`, `11_supplement_template.py` and `09_build_paper.py` with the path to Tectonic.

Scripts print and save totals and averages only. Predictions for individual patients stay in `Results/private`, outside this repository.
