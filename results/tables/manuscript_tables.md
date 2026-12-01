### Table 3. Pooled forecast error across all temporal folds

| family | model_label | RMSE_RH | RMSE_T |
|---|---|---|---|
| Reference | Climatology | 3.663 | 0.911 |
| Reference | Seasonal naive | 3.678 | 0.989 |
| Reference | Trend + season OLS | 4.079 | 0.760 |
| Statistical | VAR (seasonal difference) | 2.634 | 0.807 |
| Statistical | SARIMA | 2.724 | 0.733 |
| Statistical | SARIMAX + covariates | 2.780 | 1.180 |
| ML | XGBoost | 3.001 | 0.820 |
| ML | Ridge | 3.009 | 0.908 |
| Deep | CNN-LSTM + station embedding | 3.158 | 0.860 |
| Deep | CNN-LSTM | 3.213 | 0.861 |
| Deep | LSTM | 3.264 | 0.866 |
| Deep | CNN-LSTM + attention | 3.299 | 0.852 |
| Deep | CNN | 3.380 | 0.918 |

### Table 4. Per-fold RMSE

| split | target | Climatology | SARIMA | VAR (seasonal difference) | XGBoost | CNN-LSTM |
|---|---|---|---|---|---|---|
| holdout 2016 2025 | rh | 3.804 | 2.706 | 2.707 | 3.001 | 3.299 |
| wf1 2011 2013 | rh | 3.126 | 2.719 | 2.226 | 3.022 | 2.934 |
| wf2 2014 2016 | rh | 3.428 | 2.832 | 2.555 | 3.036 | 3.091 |
| wf3 2017 2019 | rh | 3.214 | 2.434 | 2.610 | 2.629 | 3.055 |
| wf4 2020 2022 | rh | 3.940 | 2.889 | 2.820 | 3.195 | 3.519 |
| wf5 2023 2025 | rh | 4.044 | 2.787 | 2.679 | 3.097 | 3.145 |
| holdout 2016 2025 | tmean | 0.975 | 0.743 | 0.812 | 0.865 | 0.883 |
| wf1 2011 2013 | tmean | 0.680 | 0.729 | 0.798 | 0.694 | 0.774 |
| wf2 2014 2016 | tmean | 0.865 | 0.692 | 0.829 | 0.840 | 0.821 |
| wf3 2017 2019 | tmean | 0.780 | 0.759 | 0.901 | 0.784 | 0.949 |
| wf4 2020 2022 | tmean | 0.918 | 0.725 | 0.701 | 0.755 | 0.825 |
| wf5 2023 2025 | tmean | 1.048 | 0.724 | 0.779 | 0.863 | 0.850 |

### Table 5. Paired significance against SARIMA

| target | contrast | median_delta_rmse | folds_better | folds_dm_significant_better | folds_bootstrap_ci_excludes_zero | n_folds |
|---|---|---|---|---|---|---|
| rh | SARIMA vs Climatology | -0.916 | 6 | 6 | 6 | 6 |
| rh | VAR (seasonal difference) vs SARIMA | -0.089 | 4 | 2 | 2 | 6 |
| rh | SARIMAX + covariates vs SARIMA | 0.044 | 2 | 0 | 0 | 6 |
| rh | XGBoost vs SARIMA | 0.299 | 0 | 0 | 0 | 6 |
| rh | Ridge vs SARIMA | 0.303 | 0 | 0 | 0 | 6 |
| rh | CNN-LSTM + station embedding vs SARIMA | 0.392 | 0 | 0 | 0 | 6 |
| rh | CNN-LSTM vs SARIMA | 0.476 | 0 | 0 | 0 | 6 |
| rh | CNN-LSTM + attention vs SARIMA | 0.507 | 0 | 0 | 0 | 6 |
| rh | LSTM vs SARIMA | 0.515 | 0 | 0 | 0 | 6 |
| rh | CNN vs SARIMA | 0.692 | 0 | 0 | 0 | 6 |
| rh | Climatology vs SARIMA | 0.916 | 0 | 0 | 0 | 6 |
| rh | Seasonal naive vs SARIMA | 0.977 | 0 | 0 | 0 | 6 |
| rh | Trend + season OLS vs SARIMA | 1.110 | 0 | 0 | 0 | 6 |
| tmean | SARIMA vs Climatology | -0.183 | 5 | 4 | 4 | 6 |
| tmean | Trend + season OLS vs SARIMA | 0.033 | 2 | 2 | 1 | 6 |
| tmean | VAR (seasonal difference) vs SARIMA | 0.069 | 1 | 0 | 0 | 6 |
| tmean | XGBoost vs SARIMA | 0.076 | 1 | 1 | 1 | 6 |
| tmean | CNN-LSTM + station embedding vs SARIMA | 0.103 | 0 | 0 | 0 | 6 |
| tmean | CNN-LSTM + attention vs SARIMA | 0.107 | 0 | 0 | 0 | 6 |
| tmean | CNN-LSTM vs SARIMA | 0.128 | 0 | 0 | 0 | 6 |
| tmean | LSTM vs SARIMA | 0.143 | 0 | 0 | 0 | 6 |
| tmean | Ridge vs SARIMA | 0.144 | 0 | 0 | 0 | 6 |
| tmean | CNN vs SARIMA | 0.158 | 0 | 0 | 0 | 6 |
| tmean | Climatology vs SARIMA | 0.183 | 1 | 1 | 1 | 6 |
| tmean | Seasonal naive vs SARIMA | 0.244 | 0 | 0 | 0 | 6 |
| tmean | SARIMAX + covariates vs SARIMA | 0.417 | 0 | 0 | 0 | 6 |

### Table 6. CNN-LSTM predictor ablation (2016-2025 holdout)

| predictor set | RMSE_RH | RMSE_T |
|---|---|---|
| full | 3.419 | 0.888 |
| no_cloud_wind | 3.141 | 0.882 |
| no_spi | 3.391 | 0.903 |
| target_history_only | 2.997 | 0.841 |

### Table 7. Leave-stations-out transfer (RMSE by fold)

| model | rh loso1 | rh loso2 | rh loso3 | rh loso4 | rh loso5 | tmean loso1 | tmean loso2 | tmean loso3 | tmean loso4 | tmean loso5 |
|---|---|---|---|---|---|---|---|---|---|---|
| clim_local | 3.013 | 4.792 | 4.226 | 3.117 | 3.455 | 0.996 | 1.003 | 0.899 | 0.935 | 1.024 |
| clim_national | 3.713 | 6.239 | 4.617 | 3.964 | 4.252 | 1.194 | 1.244 | 1.072 | 1.106 | 1.220 |
| cnn_lstm_pooled | 3.464 | 4.123 | 3.413 | 4.114 | 3.543 | 0.985 | 0.854 | 0.927 | 0.979 | 0.914 |
| sarima_local | 2.623 | 3.080 | 2.811 | 2.537 | 2.514 | 0.733 | 0.746 | 0.755 | 0.752 | 0.742 |

### Table 8. Error by season

| target | season | n | Climatology | SARIMA | XGBoost | CNN-LSTM |
|---|---|---|---|---|---|---|
| rh | dry | 2706 | 4.179 | 3.173 | 3.576 | 3.785 |
| rh | monsoon | 2200 | 3.199 | 2.284 | 2.372 | 2.578 |
| rh | other | 550 | 3.352 | 2.195 | 2.537 | 2.657 |
| rh | pre_monsoon | 1100 | 3.309 | 2.574 | 2.783 | 3.079 |
| tmean | dry | 2706 | 1.000 | 0.909 | 0.956 | 1.065 |
| tmean | monsoon | 2200 | 0.875 | 0.541 | 0.708 | 0.639 |
| tmean | other | 550 | 0.729 | 0.594 | 0.666 | 0.594 |
| tmean | pre_monsoon | 1100 | 0.831 | 0.640 | 0.734 | 0.798 |

### Table 9. Error in extreme months

| target | regime | n | Climatology | SARIMA | XGBoost | CNN-LSTM |
|---|---|---|---|---|---|---|
| rh | bottom5 | 336 | 5.639 | 5.038 | 5.668 | 5.010 |
| rh | middle | 5885 | 3.570 | 2.522 | 2.785 | 3.098 |
| rh | top5 | 334 | 2.620 | 2.824 | 2.772 | 2.897 |
| tmean | bottom5 | 334 | 0.772 | 1.029 | 0.892 | 1.103 |
| tmean | middle | 5885 | 0.854 | 0.682 | 0.756 | 0.800 |
| tmean | top5 | 336 | 1.683 | 1.130 | 1.523 | 1.445 |