import numpy as np
import pandas as pd
from sklearn.utils import resample

def bootstrap_variable_select(data_boot, bootstrap_sample_fraction, bootstrap_reps, y,
                              numb_questions, alpha, weight, penalty_vector, fam='binomial', iter=100):
    numb_coefficients = len(penalty_vector)
    coeff_matrix = np.empty((bootstrap_reps, numb_coefficients))
    row_index = np.arange(len(data_boot))
    
    for i in range(bootstrap_reps):
        sample_rows = resample(row_index, replace=False, 
                               n_samples=int(round(len(data_boot) * bootstrap_sample_fraction)))
        if iter and (i % iter == 0):
            print(f"Iteration {i}")
        coeff_matrix[i, :] = coefficients_elastic_net(data_boot.iloc[sample_rows, :], 
                                                      y[sample_rows], alpha, weight, penalty_vector)
    
    coeff_matrix2 = coeff_matrix.copy()
    coeff_matrix[coeff_matrix != 0] = 1
    f_coeff = coeff_matrix.mean(axis=0)
    frequency_df = pd.DataFrame({'frequency': f_coeff, 'variable_name': data_boot.columns})
    
    mean_coeff = coeff_matrix2.mean(axis=0)
    mean_coeff_df = pd.DataFrame({'Mean_coeff': mean_coeff, 'frequency': frequency_df})
    mean_coeff_df.to_csv('Freq_selected_variables.csv')
    
    select_question = frequency_df[frequency_df['frequency'] == frequency_df['frequency'].max()]
    select_question = select_question.drop_duplicates(subset='variable_name')
    select_question['selector_indicator'] = np.where(select_question['frequency'] < 
                                                     select_question['frequency'].nlargest(numb_questions).min(),
                                                     0, 1)
    
    stable_merged_df = select_question[select_question['selector_indicator'] != 0]
    stable_coef_names = stable_merged_df['variable_name']
    
    return stable_coef_names.tolist()
