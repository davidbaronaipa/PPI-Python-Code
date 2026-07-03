################################################################################
# Execute code
#
# Outputs Scorecard, Look-up Table and Predicted scores for the testing sample
# Requires running 00_Master first (or equivalent configuration)
################################################################################

import importlib.util
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

# Load 00_Master.py (name starts with a digit so standard import won't work)
_master_path = Path(__file__).parent / "00_Master.py"
_spec = importlib.util.spec_from_file_location("master", _master_path)
_master = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_master)

# Unpack all config variables into this module's namespace
clean = _master.clean
results = _master.results
survey_data = _master.survey_data
question_key = _master.question_key
ID = _master.ID
weight_name = _master.weight_name
region_name = _master.region_name
target_base = _master.target_base
target = _master.target
candidate_feature_first_col = _master.candidate_feature_first_col
candidate_feature_last_col = _master.candidate_feature_last_col
numb_questions = _master.numb_questions
prop_trained = _master.prop_trained
alpha_i = _master.alpha_i
bootstrap_size_selection = _master.bootstrap_size_selection
bootstrap_sample = _master.bootstrap_sample
bootstrap_error_reps = _master.bootstrap_error_reps
bootstrap_sample_size = _master.bootstrap_sample_size
bootstrap_error_sample_size = _master.bootstrap_error_sample_size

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
    split_data,
    stable_elastic_net,
)

warnings.filterwarnings("ignore")


# ==================== STEP 1: Load Stata dataset ====================
survey_data = Input_Stata_Data(data=survey_data, clean=clean)
question_key = input_question_key(data=question_key, clean=clean)

# Automatically calculate necessary values
qkey_num = column_number = list(question_key.columns).index("unique_q_number")

# Derive the question number for the subnational region (prefix match on region_name)
sub_question_number = question_key.loc[
    question_key["variable_name"].str.startswith(region_name), "unique_q_number"
].iloc[0]

region_names = question_key.loc[
    question_key["unique_q_number"] == sub_question_number, "variable_name"
].tolist()
region_number = len(region_names)

# Auto-derive candidate feature column indices from where qkey variables appear in survey_data
# This is more robust than hardcoding indices from the R config
_survey_cols = list(survey_data.columns)
_qkey_vars = question_key["variable_name"].tolist()
candidate_feature_first_col = _survey_cols.index(_qkey_vars[0])
candidate_feature_last_col = _survey_cols.index(_qkey_vars[-1])


# ==================== STEP 2: Split data and build penalty vector ====================
np.random.seed(1234)
split_result = split_data(data=survey_data, prop_trained=prop_trained)
train_data = split_result["train_data"]
boot_sample_frac = bootstrap_sample / len(train_data)
test_data = split_result["test_data"]

# Penalty factor: 0 for subnational region question, 1 for all other variables
penalty_vector_full = np.ones(len(question_key))
penalty_vector_full[:region_number] = 0


# ==================== STEP 3: Loop over number of questions ====================
for nq in numb_questions:
    start_time = time.time()
    print(f"Looping through the {nq} question model.")

    alpha_cv_error = []
    stable_fit_list = []

    for a in alpha_i:
        # Bootstrap variable selection on training data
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
        cv_error = stable_fit_model["min_cv_error"]
        alpha_cv_error.append(cv_error)
        stable_fit_list.append(stable_fit)

    # Select the elastic net with the optimal alpha
    best_alpha_idx = int(np.argmin(alpha_cv_error))
    selected_stable_elastic_net = stable_fit_list[best_alpha_idx]
    coefficient_names_train = list(selected_stable_elastic_net.feature_names_in_)
    optimal_alpha = alpha_i[best_alpha_idx]
    print("            Chose most predictive indicators")

    # ==================== STEP 5: For chosen alpha, loop over poverty lines ====================
    targetting_error = pd.DataFrame()
    poverty_error = pd.DataFrame()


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
        selected_lambda = stable_fit_train_list["median_lambda"]
        # Extract coefficients for the selected lambda (excluding intercept)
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
        score_train = scorecardtrain[1]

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

        lookup_data = pd.DataFrame({
            "score_train": score_train,
            "predicted_prob_train": predicted_prob_train,
        })
        lookup_table = create_lookup_table(lookup_data)

        # ==================== STEP 8: Estimate prediction errors on test set ====================
        pred_score_pr = prob_lookup_table(lookup_table, score_test)
        test_data_pr = test_data.copy()
        test_data_pr["pred_score_pr"] = pred_score_pr.values

        test_data_target = test_data.copy()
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
        error_full["obs"] = bootstrap_sample_size
        error_full["zone"] = "full"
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

    alpha_cv_error = []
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
        cv_error = stable_fit_model["min_cv_error"]
        alpha_cv_error.append(cv_error)
        stable_fit_list.append(stable_fit)

    best_alpha_idx = int(np.argmin(alpha_cv_error))
    selected_stable_elastic_net = stable_fit_list[best_alpha_idx]
    coefficient_names_survey = list(selected_stable_elastic_net.feature_names_in_)
    optimal_alpha = alpha_i[best_alpha_idx]

    lookup = pd.DataFrame({"Score": range(0, 101)})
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
        selected_lambda = stable_fit_survey_list["median_lambda"]
        coefficient_survey = get_coefficients(stable_fit_survey, s=selected_lambda)

        scorecardsurvey = scorecard_function(
            data=survey_data,
            y=pov,
            coef_vector=coefficient_survey,
            stable_coef_names=coefficient_names_survey,
            question_key=question_key,
        )
        scorecard_survey = scorecardsurvey[0].copy()
        score_survey = scorecardsurvey[1]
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

        lookup = lookup.merge(lookup_table_survey, on="Score", how="left")
        scorecard = scorecard.merge(scorecard_survey, on="stable_coef_names", how="left")

    scorecard.to_csv(f"{results}//Scorecard_{nq}q_ALLpovlines.csv", index=True)
    lookup.to_csv(f"{results}//Lookup_table_{nq}q_ALLpovlines.csv", index=True)

    end_time = time.time()
    print(f"     Finished the {nq} question model.")
    print(f"     Elapsed time: {end_time - start_time:.2f} seconds")


# ==================== STEP 10: Output predicted scores for test sample ====================
# (Updated 2/13/2024: uses scorecard + lookup table instead of raw model predictions)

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

# Cap all final scores at 100
f_score_cols = [c for c in test_sc.columns if c.startswith("f_score_")]
test_sc[f_score_cols] = test_sc[f_score_cols].clip(upper=100)

keep_cols = [ID, weight_name] + f_score_cols + region_names + list(target)
test_sc = test_sc[[c for c in keep_cols if c in test_sc.columns]]

# 10.2 Find probability for each score from the Lookup Table
test_pr_comp = test_sc[[ID, weight_name] + region_names + list(target)].copy()

for pov_line in target:
    print(pov_line)
    id_test_sc = f"f_score_{pov_line}"
    score_test_pov = test_sc[[ID, id_test_sc]].rename(columns={id_test_sc: "Score"})

    pred = score_test_pov.merge(lookup[["Score", pov_line]], on="Score", how="left")
    pred_score_name = f"pred_score_pr_{pov_line}"
    pred = pred.rename(columns={pov_line: pred_score_name}).drop(columns=["Score"])

    test_pr_comp = test_pr_comp.merge(pred, on=ID, how="outer")

test_pr_comp.to_csv(f"{results}//Predicted_scores_{nq}q_ALL.csv", index=True)

