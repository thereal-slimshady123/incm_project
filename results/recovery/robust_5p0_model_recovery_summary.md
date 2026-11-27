# Model recovery for the robust C1 model class (fitted parameters, each mouse's own design)

30 synthetic data sets (10 mice x generators), each fitted with M1, M2, M3 (robust settings, one fit seed, common-seed re-scoring).

Confusion matrix (rows = generating model, columns = lowest BIC):

| true | M1 | M2 | M3 |
|---|---|---|---|
| M1 | 10 | 0 | 0 |
| M2 | 0 | 9 | 1 |
| M3 | 0 | 2 | 8 |

P(recovered | true): M1 100%, M2 90%, M3 80%

Delta BIC under each generating model (positive d_M1_M2 = M1 worse than M2):

fit_model  d_M1_M2                       d_M3_M2                     
              mean median    min     max    mean median    min    max
true_model                                                           
M1          -172.5  -84.2 -588.8   -27.2    81.3   62.3  -46.3  373.1
M2           420.0  311.7  -56.2  1181.9   129.4   64.5  -62.7  410.8
M3           381.6  334.8  -25.8   990.8  -105.7  -56.1 -408.3   17.9

Observed (real mice, same variant): mean dBIC M1-M2 = 345.7, M3-M2 = 75.0
