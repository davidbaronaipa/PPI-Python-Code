import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from glum import GeneralizedLinearRegressor, GeneralizedLinearRegressorCV
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def Input_Stata_Data(data, clean=""):
    """Read a Stata .dta file."""
    return pd.read_stata(clean + data, convert_categoricals=False)


def input_question_key(data, clean=""):
    """Read the question key CSV."""
    return pd.read_csv(clean + data)


# ---------------------------------------------------------------------------
# Data splitting
# ---------------------------------------------------------------------------

def split_data(data, prop_trained=0.66):
    """Split data into train/test sets without replacement."""
    sample_size = int(np.floor(prop_trained * len(data)))
    train_index = np.random.choice(len(data), size=sample_size, replace=False)
    mask = np.zeros(len(data), dtype=bool)
    mask[train_index] = True
    train_data = data.iloc[mask].reset_index(drop=True)
    test_data = data.iloc[~mask].reset_index(drop=True)
    return {"train_data": train_data, "test_data": test_data}


# ---------------------------------------------------------------------------
# Internal: elastic net coefficients for one bootstrap sample
# ---------------------------------------------------------------------------

def coefficients_elastic_net(
    data_var_select,
    y,
    weight,
    candidate_feature_first_col,
    candidate_feature_last_col,
    alpha,
    penalty_vector,
    nfold=10,
):
    """Fit elastic-net logit via CV; return coefficient vector (no intercept).

    Uses glum.GeneralizedLinearRegressorCV which supports per-feature penalty
    weights (P1, P2) equivalent to R glmnet's penalty.factor argument.
    Features with penalty_vector[j]=0 are unpenalized (always included).
    """
    input_matrix = data_var_select.iloc[
        :, candidate_feature_first_col : candidate_feature_last_col + 1
    ].values.astype(float)
    target_vector = data_var_select[y].values.astype(float)
    w = data_var_select[weight].values.astype(float)

    model = GeneralizedLinearRegressorCV(
        family="binomial",
        l1_ratio=alpha,
        P1=penalty_vector,
        P2=penalty_vector,
        cv=nfold,
        fit_intercept=True,
        max_iter=1000,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(input_matrix, target_vector, sample_weight=w)

    return model.coef_


# ---------------------------------------------------------------------------
# Bootstrap variable selection
# ---------------------------------------------------------------------------

def bootstrap_variable_select(
    data_boot,
    bootstrap_sample_fraction,
    bootstrap_reps,
    question_key,
    y,
    numb_questions,
    alpha,
    weight,
    penalty_vector,
    candidate_feature_first_col,
    candidate_feature_last_col,
    clean,
    nfold=10,
):
    """Select stable indicators via bootstrap elastic-net frequency analysis."""
    numb_coefficients = candidate_feature_last_col - candidate_feature_first_col + 1
    coeff_matrix = np.full((bootstrap_reps, numb_coefficients), np.nan)
    row_index = np.arange(len(data_boot))
    qkey_num = list(question_key.columns).index("unique_q_number")

    for i in range(bootstrap_reps):
        sample_rows = np.random.choice(
            row_index,
            size=int(round(len(data_boot) * bootstrap_sample_fraction)),
            replace=False,
        )
        coeff_matrix[i, :] = coefficients_elastic_net(
            data_var_select=data_boot.iloc[sample_rows],
            y=y,
            weight=weight,
            candidate_feature_first_col=candidate_feature_first_col,
            candidate_feature_last_col=candidate_feature_last_col,
            alpha=alpha,
            penalty_vector=penalty_vector,
            nfold=nfold,
        )

    coeff_matrix2 = coeff_matrix.copy()
    f_coeff = np.nanmean((coeff_matrix != 0).astype(float), axis=0)

    variable_names = question_key["variable_name"].values
    unique_q_numbers = question_key["unique_q_number"].values

    frequency_df = pd.DataFrame(
        {
            "frequency": f_coeff,
            "variable_name": variable_names,
            "unique_q_number": unique_q_numbers,
        }
    )
    frequency_df["max_freq"] = frequency_df.groupby("unique_q_number")[
        "frequency"
    ].transform("max")

    mean_coeff_df = pd.DataFrame(
        {
            "Mean_coeff": np.nanmean(coeff_matrix2, axis=0),
            "frequency": f_coeff,
            "variable_name": variable_names,
            "unique_q_number": unique_q_numbers,
        }
    )
    mean_coeff_df.to_csv(clean + "Freq_selected_variables.csv", index=True)

    select_question = frequency_df[
        frequency_df["frequency"] == frequency_df["max_freq"]
    ].drop_duplicates(subset="unique_q_number").copy()

    top_threshold = select_question["max_freq"].nlargest(numb_questions).min()
    select_question["selector_indicator"] = (
        select_question["max_freq"] >= top_threshold
    ).astype(int)

    merged_df = question_key.merge(
        select_question[["unique_q_number", "selector_indicator"]], on="unique_q_number"
    )
    stable_merged_df = merged_df[merged_df["selector_indicator"] != 0]
    return stable_merged_df["variable_name"].tolist()


# ---------------------------------------------------------------------------
# Stable elastic net (repeated CV + final model)
# ---------------------------------------------------------------------------

def stable_elastic_net(
    data,
    y,
    weight,
    input_first_col,
    input_last_col,
    alpha,
    stable_coef,
    nfold=10,
    repeat_cv=5,
):
    """Fit elastic-net logit: repeat CV to find median lambda, then fit final model."""
    stable_input_matrix = data[stable_coef].values
    target_vector = data[y].values
    w = data[weight].values

    lambdas = []
    cv_errors = []

    for _ in range(repeat_cv):
        model_cv = LogisticRegressionCV(
            penalty="elasticnet",
            solver="saga",
            l1_ratios=[alpha],
            cv=nfold,
            max_iter=2000,
            scoring="neg_log_loss",
            fit_intercept=True,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model_cv.fit(stable_input_matrix, target_vector, sample_weight=w)

        best_C = model_cv.C_[0]
        lambdas.append(1.0 / best_C)

        pos_class = model_cv.classes_[1]
        scores_mean = model_cv.scores_[pos_class].mean(axis=0)
        cv_errors.append(-scores_mean[np.argmax(scores_mean)])

    median_lambda = float(np.median(lambdas))
    median_cv_error = float(np.median(cv_errors))

    final_model = LogisticRegression(
        penalty="elasticnet",
        solver="saga",
        l1_ratio=alpha,
        C=1.0 / median_lambda,
        max_iter=2000,
        fit_intercept=True,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        final_model.fit(stable_input_matrix, target_vector, sample_weight=w)

    final_model.feature_names_in_ = np.array(stable_coef)

    return {
        "final_elastic_net": final_model,
        "median_lambda": median_lambda,
        "min_cv_error": median_cv_error,
    }


# ---------------------------------------------------------------------------
# Extract coefficients from a fitted model
# ---------------------------------------------------------------------------

def get_coefficients(model, s=None):
    """Return the coefficient vector from a fitted sklearn logistic model.

    The s (lambda) argument is accepted for API compatibility but ignored
    because the sklearn model is already fitted at a single regularization
    strength.
    """
    return model.coef_[0]


# ---------------------------------------------------------------------------
# Scorecard builder
# ---------------------------------------------------------------------------

def scorecard_function(
    data,
    y,
    coef_vector,
    stable_coef_names,
    question_key,
    input_first_col=None,
    input_last_col=None,
):
    """Build a 0-100 scorecard from elastic-net coefficients.

    Returns (scorecard DataFrame, score array).
    """
    input_matrix = data[stable_coef_names].values
    scorecard_coef = np.array(coef_vector, dtype=float)

    # Shift so the largest coefficient = 0; all others are <= 0
    scorecard_coeff = scorecard_coef - scorecard_coef.max()

    score_indicators = pd.DataFrame(
        {"variable_name": stable_coef_names, "scorecard_coeff": scorecard_coeff}
    )
    score_indicators_q = question_key.merge(score_indicators, on="variable_name")

    # Per question, the min shifted coeff = the maximum possible score contribution
    score_indicators_q["max_score"] = score_indicators_q.groupby("unique_q_number")[
        "scorecard_coeff"
    ].transform("min")

    select_score = score_indicators_q[
        score_indicators_q["max_score"] == score_indicators_q["scorecard_coeff"]
    ]
    maximum_score = select_score["scorecard_coeff"].sum()

    scorecard_coef_std = np.round(scorecard_coeff * 100.0 / maximum_score).astype(int)

    scorecard = pd.DataFrame(
        {"stable_coef_names": stable_coef_names, "scorecard_coef_std": scorecard_coef_std}
    )

    score = np.clip(input_matrix @ scorecard_coef_std, None, 100)

    return scorecard, score


# ---------------------------------------------------------------------------
# Prediction function
# ---------------------------------------------------------------------------

def prediction_function(
    data,
    y,
    glm_object,
    stable_coef_names,
    lam,
    pred_type="response",
    weight=None,
    input_first_col=None,
    input_last_col=None,
):
    """Predict P(poor) for each observation using the fitted sklearn model."""
    stable_input_matrix = data[stable_coef_names].values
    return glm_object.predict_proba(stable_input_matrix)[:, 1]


# ---------------------------------------------------------------------------
# Lookup table (score → probability via logistic smooth)
# ---------------------------------------------------------------------------

def create_lookup_table(lookup_data):
    """Fit a logistic curve of prob ~ score and evaluate at integer scores 0-100."""
    col_score = lookup_data.columns[0]
    col_prob = lookup_data.columns[1]

    X = lookup_data[[col_score]].values.astype(float)
    y = np.clip(lookup_data[col_prob].values.astype(float), 1e-6, 1 - 1e-6)

    X_sm = sm.add_constant(X)
    glm_model = sm.GLM(y, X_sm, family=sm.families.Binomial()).fit(disp=False)

    new_scores = np.arange(0, 101, dtype=float).reshape(-1, 1)
    new_X = sm.add_constant(new_scores, has_constant="add")
    fitted_results = glm_model.predict(new_X)

    return pd.DataFrame(
        {"fitted_results": fitted_results, "Score": np.arange(0, 101, dtype=int)}
    )


def prob_lookup_table(table, score):
    """Map a vector of integer scores to predicted probabilities via the lookup table."""
    score_df = pd.DataFrame({"Score": np.round(score).astype(int)}).reset_index(drop=True)
    score_df["_id"] = range(len(score_df))
    merged = score_df.merge(table, on="Score", how="left").sort_values("_id")
    return merged["fitted_results"].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Bootstrap targeting error
# ---------------------------------------------------------------------------

def bootstrap_test(data_boot_test, y, bootstrap_sample_size, bootstrap_reps, score):
    """Estimate exclusion/inclusion error CIs via bootstrap.

    Returns a DataFrame with one row per cutoff (5–95, step 5) and columns:
    cutoff, 2.5%_excl, 5%_excl, 50%_excl, 95%_excl, 97.5%_excl,
    2.5%_incl, 5%_incl, 50%_incl, 95%_incl, 97.5%_incl.
    """
    values = list(range(5, 96, 5))
    n = len(values)
    row_df = np.arange(len(data_boot_test))
    error_matrix = np.full((bootstrap_reps, n * 2), np.nan)

    for i in range(bootstrap_reps):
        sample_rows = np.random.choice(row_df, size=bootstrap_sample_size, replace=False)
        sub = data_boot_test.iloc[sample_rows]
        scores_i = sub[score].values
        y_i = sub[y].values
        total_poor = np.sum(y_i)
        total_nonpoor = np.sum(1 - y_i)

        for idx, prob in enumerate(values):
            error_matrix[i, idx] = (
                np.sum((scores_i >= prob) & (y_i == 1)) / total_poor
                if total_poor > 0
                else np.nan
            )
            error_matrix[i, n + idx] = (
                np.sum((scores_i < prob) & (y_i == 0)) / total_nonpoor
                if total_nonpoor > 0
                else np.nan
            )

    q = np.nanquantile(error_matrix, [0.025, 0.05, 0.5, 0.95, 0.975], axis=0)
    excl_q = q[:, :n]
    incl_q = q[:, n:]

    col_names = [
        "cutoff",
        "2.5%_excl", "5%_excl", "50%_excl", "95%_excl", "97.5%_excl",
        "2.5%_incl", "5%_incl", "50%_incl", "95%_incl", "97.5%_incl",
    ]
    rows = [
        [cutoff] + list(excl_q[:, idx]) + list(incl_q[:, idx])
        for idx, cutoff in enumerate(values)
    ]
    return pd.DataFrame(rows, columns=col_names)


# ---------------------------------------------------------------------------
# Bootstrap poverty rate error
# ---------------------------------------------------------------------------

def bootstrap_pov_test(
    data_boot_test,
    y,
    bootstrap_sample_size,
    bootstrap_reps,
    weight,
    score_probability,
    train_data=None,
):
    """Estimate demeaned poverty rate error CIs via bootstrap.

    Returns a list of 3 values: [q025_model, q025_random, mean_error_model].
    """
    error_matrix = np.full((bootstrap_reps, 2), np.nan)
    row_df = np.arange(len(data_boot_test))

    for i in range(bootstrap_reps):
        sample_rows = np.random.choice(row_df, size=bootstrap_sample_size, replace=False)
        sub = data_boot_test.iloc[sample_rows]
        pr_error = np.average(sub[score_probability].values - sub[y].values,
                              weights=sub[weight].values) * 100
        pr_error_benchmark = (
            np.mean(train_data[y].mean() - sub[y].values) * 100
            if train_data is not None
            else np.nan
        )
        error_matrix[i, :] = [pr_error, pr_error_benchmark]

    mean_error_model = float(np.nanmean(error_matrix[:, 0]))
    demeaned = np.column_stack(
        [
            error_matrix[:, 0] - mean_error_model,
            error_matrix[:, 1] - np.nanmean(error_matrix[:, 1]),
        ]
    )
    errors = np.nanquantile(demeaned, [0.025, 0.975], axis=0)

    return [float(errors[0, 0]), float(errors[0, 1]), mean_error_model]
