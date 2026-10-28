| Comparison                      |   N_Seeds |   Wilcoxon_W_AUC |   p_value_AUC | AUC_Significant (p<0.05)   |   Wilcoxon_W_Acc |   p_value_Acc | Acc_Significant (p<0.05)   |
|:--------------------------------|----------:|-----------------:|--------------:|:---------------------------|-----------------:|--------------:|:---------------------------|
| F-HGA-PSO vs Default XGBoost    |         5 |                0 |        0.0625 | False                      |                4 |        0.4375 | False                      |
| F-HGA-PSO vs Grid Search        |         5 |                1 |        0.125  | False                      |                3 |        0.3125 | False                      |
| F-HGA-PSO vs Random Search      |         5 |                4 |        0.4375 | False                      |                7 |        1      | False                      |
| F-HGA-PSO vs Optuna TPE         |         5 |                7 |        1      | False                      |                5 |        0.5625 | False                      |
| F-HGA-PSO vs Standard GA (DEAP) |         5 |                7 |        1      | False                      |                7 |        1      | False                      |
| F-HGA-PSO vs Standard PSO       |         5 |                2 |        0.1875 | False                      |                4 |        0.4375 | False                      |
| F-HGA-PSO vs HGA-PSO (No Fuzzy) |         5 |                7 |        1      | False                      |                5 |        0.625  | False                      |