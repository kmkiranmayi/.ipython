# =========================
# 4. RESOLUTION ALGORITHM
# =========================

def resolution(clauses):
    new = set()

    while True:
        pairs = [(clauses[i], clauses[j])
                 for i in range(len(clauses))
                 for j in range(i + 1, len(clauses))]

        for c1, c2 in pairs:
            for literal in c1:
                if f"~{literal}" in c2:
                    resolvent = (c1 | c2) - {literal, f"~{literal}"}
                    if not resolvent:
                        return True
                    new.add(frozenset(resolvent))

        if new.issubset(set(map(frozenset, clauses))):
            return False

        clauses.extend(list(map(set, new)))


clauses = [
    {"A"},
    {"~A", "B"},
    {"~B"}
]

print("Resolution Result:", resolution(clauses))


# =========================
# 5. REGRESSION MODELS
# =========================

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# Dataset
data = {
    'X1': [1, 2, 3, 4, 5],
    'X2': [2, 1, 4, 3, 5],
    'Y': [3, 4, 6, 8, 10]
}

df = pd.DataFrame(data)

X1 = df[['X1']]
X_multiple = df[['X1', 'X2']]
y = df['Y']

# -------- Simple Linear Regression --------
slr = LinearRegression()
slr.fit(X1, y)
pred_slr = slr.predict(X1)

# -------- Multiple Linear Regression --------
mlr = LinearRegression()
mlr.fit(X_multiple, y)
pred_mlr = mlr.predict(X_multiple)

# -------- Polynomial Regression --------
poly = PolynomialFeatures(degree=2)
X_poly = poly.fit_transform(X1)

pr = LinearRegression()
pr.fit(X_poly, y)
pred_pr = pr.predict(X_poly)

# -------- Evaluation --------
print("\nRegression Model\t\tR2\tMAE\tRMSE")

print("Simple Linear Regression\t",
      round(r2_score(y, pred_slr), 2), "\t",
      round(mean_absolute_error(y, pred_slr), 2), "\t",
      round(np.sqrt(mean_squared_error(y, pred_slr)), 2))

print("Multiple Linear Regression",
      round(r2_score(y, pred_mlr), 2), "\t",
      round(mean_absolute_error(y, pred_mlr), 2), "\t",
      round(np.sqrt(mean_squared_error(y, pred_mlr)), 2))

print("Polynomial Regression\t",
      round(r2_score(y, pred_pr), 2), "\t",
      round(mean_absolute_error(y, pred_pr), 2), "\t",
      round(np.sqrt(mean_squared_error(y, pred_pr)), 2))