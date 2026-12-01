### Table 10. Zone characteristics

| zone (stations) | Mean RH (%) | Mean temperature (°C) | Mean rainfall (mm) | RH seasonal amplitude (%) | Temperature amplitude (°C) | RH interannual SD (%) | Temperature interannual SD (°C) |
|---|---|---|---|---|---|---|---|
| Coastal (8) | 81.33 | 26.27 | 213.11 | 14.42 | 9.91 | 2.94 | 0.68 |
| Inland (12) | 78.83 | 25.96 | 172.89 | 18.37 | 11.05 | 3.20 | 0.76 |
| Hill (2) | 79.41 | 25.58 | 204.66 | 16.42 | 10.31 | 3.28 | 0.79 |

### Table 11. Forecast error by zone (median per-station RMSE, range in brackets)

| target | model | Coastal | Inland | Hill |
|---|---|---|---|---|
| RH | Climatology | 3.12 (2.60-7.17) | 3.40 (2.59-4.40) | 3.97 (2.74-5.21) |
| RH | SARIMA | 2.34 (2.14-3.66) | 2.69 (2.17-3.67) | 2.76 (2.20-3.33) |
| RH | XGBoost | 2.48 (2.35-4.01) | 3.01 (2.31-4.19) | 3.12 (2.46-3.79) |
| RH | CNN-LSTM | 2.71 (2.38-4.66) | 3.24 (2.23-4.25) | 3.58 (2.97-4.19) |
| Temperature | Climatology | 0.84 (0.79-0.99) | 0.93 (0.72-1.09) | 0.92 (0.88-0.96) |
| Temperature | SARIMA | 0.68 (0.62-0.74) | 0.76 (0.69-0.82) | 0.75 (0.74-0.75) |
| Temperature | XGBoost | 0.75 (0.67-0.80) | 0.87 (0.74-0.99) | 0.82 (0.79-0.84) |
| Temperature | CNN-LSTM | 0.79 (0.73-0.88) | 0.89 (0.79-1.05) | 0.88 (0.88-0.88) |

### Checks

| check | result | detail |
|---|---|---|
| every panel station has a zone | PASS |  |
| zones partition the 22 stations | PASS | {'Coastal': 8, 'Hill': 2, 'Inland': 12} |
| rh/Coastal: SARIMA beats climatology | PASS | 2.34 vs 3.12 |
| rh/Coastal: SARIMA beats CNN-LSTM | PASS | 2.34 vs 2.71 |
| rh/Inland: SARIMA beats climatology | PASS | 2.69 vs 3.40 |
| rh/Inland: SARIMA beats CNN-LSTM | PASS | 2.69 vs 3.24 |
| rh/Hill: SARIMA beats climatology | PASS | 2.76 vs 3.97 |
| rh/Hill: SARIMA beats CNN-LSTM | PASS | 2.76 vs 3.58 |
| tmean/Coastal: SARIMA beats climatology | PASS | 0.68 vs 0.84 |
| tmean/Coastal: SARIMA beats CNN-LSTM | PASS | 0.68 vs 0.79 |
| tmean/Inland: SARIMA beats climatology | PASS | 0.76 vs 0.93 |
| tmean/Inland: SARIMA beats CNN-LSTM | PASS | 0.76 vs 0.89 |
| tmean/Hill: SARIMA beats climatology | PASS | 0.75 vs 0.92 |
| tmean/Hill: SARIMA beats CNN-LSTM | PASS | 0.75 vs 0.88 |
| RH: coastal error lowest, hill highest | PASS | Coastal 2.34, Inland 2.69, Hill 2.76 |