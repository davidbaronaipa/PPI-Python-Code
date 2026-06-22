################################################################################
# Execute code
#
# Reads all configuration from data/config.xlsx (same inputs as the R code).
# Outputs Scorecard, Look-up Table and Predicted scores for the testing sample.
################################################################################

import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from functions import (
    Input_Stata_Data,
    bootstrap_pov_test,
    bootstrap_test,
    bootstrap_variable_select,
    create_lookup_table,
    get_coefficients,
    input_question_key,
    prediction_function,
    prob_lookup_table,
    scorecard_function,
    stable_elastic_net,
)

warnings.filterwarnings("ignore")

# ==================== Read config.xlsx ====================
_project_root = Path(__file__).parent.parent
DATA_ROOT = _project_root / "data"
RESULTS_ROOT = _project_root / "results"
RESULTS_ROOT.mkdir(parents=True, exist_ok=True)

clean = str(DATA_ROOT) + "/"
results = str(RESULTS_ROOT) + "/"

_cfg = pd.read_excel(
    DATA_ROOT / "config.xlsx",
    sheet_name="config",
    header=None,
    usecols=[0, 1],
)
_cfg.columns = ["input_name", "input"]
_cfg = _cfg.dropna(subset=["input_name"])
_cfg["input_name"] = _cfg["input_name"].astype(str).str.strip()


def _get(name: str):
    rows = _cfg[_cfg["input_name"] == name]
    if rows.empty:
        raise KeyError(f"Config key '{name}' not found in config.xlsx")
    return rows.iloc[0]["input"]


def _get_list(name: str) -> list:
    return _cfg[_cfg["input_name"] == name]["input"].tolist()


survey_data        = str(_get("survey_data")) + str(_get("survey_data_ext"))
question_key       = str(_get("question_key")) + str(_get("question_key_ext"))
ID                 = str(_get("ID"))
weight_name        = str(_get("hh_weight_name"))
ind_weight_name    = str(_get("ind_weight_name"))
region_name        = str(_get("region_name"))
target_base        = str(_get("target_base"))
target             = [str(v) for v in _get_list("target")]
cons_var           = str(_get("cons_var"))

# config.xlsx stores 1-based R indices; convert to 0-based Python
candidate_feature_first_col = int(_get("candidate_feature_int_col")) - 1
candidate_feature_last_col  = int(_get("candidate_feature_last_col")) - 1

numb_questions     = [int(_get("numb_questions"))]
prop_trained       = float(_get("prop_trained"))
alpha_i            = [float(_get("alpha_i"))]
cv_nfold           = int(_get("cv_nfold"))

bootstrap_size_selection    = int(_get("bootstrap_size_selection"))
bootstrap_sample            = int(_get("bootstrap_sample"))
bootstrap_error_reps        = int(_get("bootstrap_error_reps"))
bootstrap_sample_size       = int(_get_list("bootstrap_sample_size")[0])
bootstrap_error_sample_size = int(_get("bootstrap_error_sample_size_from"))


# ==================== Validate config and data ====================
print("=== Config ===")
print(f"  survey_data : {survey_data}")
print(f"  question_key: {question_key}")
print(f"  target_base : {target_base}")
print(f"  target      : {target}")
print(f"  weight_name : {weight_name}")
print(f"  ID          : {ID}")

_qkey_check = pd.read_csv(clean + question_key)
_survey_check = pd.read_stata(clean + survey_data, convert_categoricals=False)

print("\n=== Checking key variables ===")
for v in [ID, weight_name, target_base] + target:
    print(f"  {v}: {'OK' if v in _survey_check.columns else 'MISSING'}")

print("\n=== Checking region_name in question key ===")
_region_matches = _qkey_check[_qkey_check["variable_name"].str.startswith(region_name)]
if len(_region_matches):
    print(f"  region_name='{region_name}': {len(_region_matches)} variable(s) found — OK")
else:
    raise ValueError(f"No variables starting with '{region_name}' found in question key")

print("\n=== Checking feature column range ===")
_survey_cols_check = list(_survey_check.columns)
_qkey_vars_check   = _qkey_check["variable_name"].tolist()
_missing = [v for v in _qkey_vars_check if v not in _survey_cols_check]
if _missing:
    raise ValueError(f"These question key variables are missing from the survey: {_missing}")
_first = _survey_cols_check.index(_qkey_vars_check[0])
_last  = _survey_cols_check.index(_qkey_vars_check[-1])
print(f"  Column range: {_first} to {_last} ({_last - _first + 1} columns, {len(_qkey_check)} qkey rows) — OK")
print()

del _qkey_check, _survey_check, _region_matches, _survey_cols_check, _qkey_vars_check, _missing, _first, _last

# ==================== STEP 1: Load Stata dataset ====================
survey_data  = Input_Stata_Data(data=survey_data, clean=clean)
question_key = input_question_key(data=question_key, clean=clean)

qkey_num = column_number = list(question_key.columns).index("unique_q_number")

sub_question_number = question_key.loc[
    question_key["variable_name"].str.startswith(region_name), "unique_q_number"
].iloc[0]

region_names  = question_key.loc[
    question_key["unique_q_number"] == sub_question_number, "variable_name"
].tolist()
region_number = len(region_names)

# Auto-derive candidate feature column indices from where qkey variables appear in survey_data
_survey_cols = list(survey_data.columns)
_qkey_vars   = question_key["variable_name"].tolist()
candidate_feature_first_col = _survey_cols.index(_qkey_vars[0])
candidate_feature_last_col  = _survey_cols.index(_qkey_vars[-1])


# ==================== STEP 2: Load train/test datasets and build penalty vector ====================
train_data       = pd.read_csv(clean + "train_data.csv")
test_data        = pd.read_csv(clean + "test_data.csv")
boot_sample_frac = bootstrap_sample / len(train_data)

penalty_vector_full = np.ones(len(question_key))
penalty_vector_full[:region_number] = 0


# ==================== STEP 3: Loop over number of questions ====================
for nq in numb_questions:
    start_time = time.time()
    print(f"Looping through the {nq} question model.")

    alpha_cv_error = []
    stable_fit_list = []

    for a in alpha_i:
        selected_questions_training = bootstrap_variable_select(
            data_boot=train_data,
            bootstrap_sample_fraction=boot_sample_frac,
            bootstrap_reps=bootstrap_size_selection,
            question_key=question_key,
            y=target_base,
            numb_questions=nq,
            alpha=a,
            weight=weight_name,
            penalty_vector=penalty_vector_full,
            candidate_feature_first_col=candidate_feature_first_col,
            candidate_feature_last_col=candidate_feature_last_col,
            clean=clean,
        )

        # ==================== STEP 4: Choose alpha minimizing CV error ====================
        stable_fit_model = stable_elastic_net(
            data=train_data,
            stable_coef=selected_questions_training,
            y=target_base,
            input_first_col=candidate_feature_first_col,
            input_last_col=candidate_feature_last_col,
            alpha=a,
            weight=weight_name,
        )

        stable_fit = stable_fit_model["final_elastic_net"]
        cv_error   = stable_fit_model["min_cv_error"]
        alpha_cv_error.append(cv_error)
        stable_fit_list.append(stable_fit)

    best_alpha_idx             = int(np.argmin(alpha_cv_error))
    selected_stable_elastic_net = stable_fit_list[best_alpha_idx]
    coefficient_names_train    = list(selected_stable_elastic_net.feature_names_in_)
    optimal_alpha              = alpha_i[best_alpha_idx]
    print("            Chose most predictive indicators")

    # ==================== STEP 5: For chosen alpha, loop over poverty lines ====================
    targetting_error = pd.DataFrame()
    poverty_error    = pd.DataFrame()

    print("                Looping through all pov rates to calibrate the model and estimate errors")
    for pov in target:
        stable_fit_train_list = stable_elastic_net(
            data=train_data,
            stable_coef=coefficient_names_train,
            y=pov,
            input_first_col=candidate_feature_first_col,
            input_last_col=candidate_feature_last_col,
            alpha=optimal_alpha,
            weight=weight_name,
        )

        stable_fit_train = stable_fit_train_list["final_elastic_net"]
        selected_lambda  = stable_fit_train_list["median_lambda"]
        coefficient_train = get_coefficients(stable_fit_train, s=selected_lambda)

        # ==================== STEP 6: Transform coefficients and build scorecard ====================
        scorecardtrain = scorecard_function(
            data=train_data,
            y=pov,
            coef_vector=coefficient_train,
            stable_coef_names=coefficient_names_train,
            question_key=question_key,
        )
        scorecard_train = scorecardtrain[0]
        score_train     = scorecardtrain[1]

        scorecardtest = scorecard_function(
            data=test_data,
            y=pov,
            coef_vector=coefficient_train,
            stable_coef_names=coefficient_names_train,
            question_key=question_key,
        )
        score_test = np.round(scorecardtest[1]).astype(int)

        # ==================== STEP 7: Predict probabilities and build lookup table ====================
        predicted_prob_train = prediction_function(
            data=train_data,
            y=pov,
            glm_object=stable_fit_train,
            stable_coef_names=coefficient_names_train,
            lam=selected_lambda,
            pred_type="response",
        )

        lookup_data  = pd.DataFrame({
            "score_train": score_train,
            "predicted_prob_train": predicted_prob_train,
        })
        lookup_table = create_lookup_table(lookup_data)

        # ==================== STEP 8: Estimate prediction errors on test set ====================
        pred_score_pr           = prob_lookup_table(lookup_table, score_test)
        test_data_pr            = test_data.copy()
        test_data_pr["pred_score_pr"] = pred_score_pr.values

        test_data_target        = test_data.copy()
        test_data_target["score_test"] = score_test

        lookup_table.columns = ["Predicted_Probability", "Score"]

        if pov == target_base:
            test_data_pr[[ID, "pred_score_pr"]].to_stata(
                f"{clean}TEST_{pov}_{nq}q.dta", write_index=False
            )

        error_full = bootstrap_test(
            data_boot_test=test_data_target,
            y=pov,
            bootstrap_sample_size=bootstrap_sample_size,
            bootstrap_reps=bootstrap_error_reps,
            score="score_test",
        )
        error_full["obs"]     = bootstrap_sample_size
        error_full["zone"]    = "full"
        error_full["povline"] = pov

        targetting_error = pd.concat([targetting_error, error_full], ignore_index=True)

        pov_error_ci_full = bootstrap_pov_test(
            data_boot_test=test_data_pr,
            y=pov,
            bootstrap_sample_size=bootstrap_error_sample_size,
            bootstrap_reps=bootstrap_error_reps,
            weight=weight_name,
            score_probability="pred_score_pr",
            train_data=train_data,
        )
        pov_error_ci_full_row = pd.DataFrame(
            [pov_error_ci_full + [bootstrap_error_sample_size, "full", pov]]
        )

        poverty_error = pd.concat([poverty_error, pov_error_ci_full_row], ignore_index=True)

        print(f"                     Calculated error rates for {pov}")

    targetting_error.to_csv(
        f"{results}//Target_Errors_{nq}q_ALLpovlines.csv", index=False
    )
    poverty_error.to_csv(
        f"{results}//PovRate_Errors_{nq}q_ALLpovlines.csv", index=False
    )
    print("                   Calculated all error rates.")

    # ==================== STEP 9: Refit on the WHOLE SAMPLE ====================
    print("            Using full sample to calibrate the final model.")
    np.random.seed(1234)

    alpha_cv_error  = []
    stable_fit_list = []

    for a in alpha_i:
        selected_questions_survey = bootstrap_variable_select(
            data_boot=survey_data,
            bootstrap_sample_fraction=boot_sample_frac,
            bootstrap_reps=bootstrap_size_selection,
            question_key=question_key,
            y=target_base,
            numb_questions=nq,
            alpha=a,
            weight=weight_name,
            penalty_vector=penalty_vector_full,
            candidate_feature_first_col=candidate_feature_first_col,
            candidate_feature_last_col=candidate_feature_last_col,
            clean=clean,
        )

        stable_fit_model = stable_elastic_net(
            data=survey_data,
            stable_coef=selected_questions_survey,
            y=target_base,
            input_first_col=candidate_feature_first_col,
            input_last_col=candidate_feature_last_col,
            alpha=a,
            weight=weight_name,
        )

        stable_fit = stable_fit_model["final_elastic_net"]
        cv_error   = stable_fit_model["min_cv_error"]
        alpha_cv_error.append(cv_error)
        stable_fit_list.append(stable_fit)

    best_alpha_idx              = int(np.argmin(alpha_cv_error))
    selected_stable_elastic_net = stable_fit_list[best_alpha_idx]
    coefficient_names_survey    = list(selected_stable_elastic_net.feature_names_in_)
    optimal_alpha               = alpha_i[best_alpha_idx]

    lookup   = pd.DataFrame({"Score": range(0, 101)})
    scorecard = pd.DataFrame({"stable_coef_names": coefficient_names_survey})

    for pov in target:
        print(f"               Calibrating model for {pov}")

        stable_fit_survey_list = stable_elastic_net(
            data=survey_data,
            stable_coef=coefficient_names_survey,
            y=pov,
            input_first_col=candidate_feature_first_col,
            input_last_col=candidate_feature_last_col,
            alpha=optimal_alpha,
            weight=weight_name,
        )

        stable_fit_survey = stable_fit_survey_list["final_elastic_net"]
        selected_lambda   = stable_fit_survey_list["median_lambda"]
        coefficient_survey = get_coefficients(stable_fit_survey, s=selected_lambda)

        scorecardsurvey = scorecard_function(
            data=survey_data,
            y=pov,
            coef_vector=coefficient_survey,
            stable_coef_names=coefficient_names_survey,
            question_key=question_key,
        )
        scorecard_survey = scorecardsurvey[0].copy()
        score_survey     = scorecardsurvey[1]
        scorecard_survey.columns = ["stable_coef_names", pov]

        predicted_prob_survey = prediction_function(
            data=survey_data,
            y=pov,
            glm_object=stable_fit_survey,
            stable_coef_names=coefficient_names_survey,
            lam=selected_lambda,
            pred_type="response",
        )

        lookup_data_survey = pd.DataFrame({
            "score_survey": score_survey,
            "predicted_prob_survey": predicted_prob_survey,
        })
        lookup_table_survey = create_lookup_table(lookup_data_survey)
        lookup_table_survey.columns = [pov, "Score"]

        lookup   = lookup.merge(lookup_table_survey, on="Score", how="left")
        scorecard = scorecard.merge(scorecard_survey, on="stable_coef_names", how="left")

    scorecard.to_csv(f"{results}//Scorecard_{nq}q_ALLpovlines.csv", index=True)
    lookup.to_csv(f"{results}//Lookup_table_{nq}q_ALLpovlines.csv", index=True)

    end_time = time.time()
    print(f"     Finished the {nq} question model.")
    print(f"     Elapsed time: {end_time - start_time:.2f} seconds")


# ==================== STEP 10: Output predicted scores for test sample ====================
# 10.1 Calculate the score for each household
test_sc = test_data.copy()

for pov_line in target:
    for coef_name in coefficient_names_survey:
        if coef_name in test_data.columns:
            score_val = scorecard.loc[
                scorecard["stable_coef_names"] == coef_name, pov_line
            ].values[0]
            test_sc[f"{coef_name}_sc_{pov_line}"] = test_sc[coef_name].apply(
                lambda x, sv=score_val: sv if x == 1 else 0
            )
        else:
            warnings.warn(f"Variable {coef_name} not found in test dataset. Skipping...")

    sc_cols = [c for c in test_sc.columns if f"_sc_{pov_line}" in c]
    test_sc[f"f_score_{pov_line}"] = test_sc[sc_cols].sum(axis=1)

f_score_cols = [c for c in test_sc.columns if c.startswith("f_score_")]
test_sc[f_score_cols] = test_sc[f_score_cols].clip(upper=100)

keep_cols = [ID, weight_name] + f_score_cols + region_names + list(target)
test_sc   = test_sc[[c for c in keep_cols if c in test_sc.columns]]

# 10.2 Find probability for each score from the Lookup Table
test_pr_comp = test_sc[[ID, weight_name] + region_names + list(target)].copy()

for pov_line in target:
    print(pov_line)
    id_test_sc     = f"f_score_{pov_line}"
    score_test_pov = test_sc[[ID, id_test_sc]].rename(columns={id_test_sc: "Score"})

    pred           = score_test_pov.merge(lookup[["Score", pov_line]], on="Score", how="left")
    pred_score_name = f"pred_score_pr_{pov_line}"
    pred           = pred.rename(columns={pov_line: pred_score_name}).drop(columns=["Score"])

    test_pr_comp   = test_pr_comp.merge(pred, on=ID, how="outer")

test_pr_comp.to_csv(f"{results}//Predicted_scores_{nq}q_ALL.csv", index=True)
