 # Product Demand Prediction

## Introduction
When a brand runs a seasonal discount, the key question is: how many more units will it sell if the price drops? This project uses machine learning to predict `Units Sold` from a product's price, so the effect of a discount can be estimated before it is offered.

The model is a **`DecisionTreeRegressor`** from scikit-learn, trained on about 150,000 sales records.

## Dataset
Source: <https://raw.githubusercontent.com/amankharwal/Website-data/master/demand.csv>

| Column | Meaning |
|---|---|
| `ID` | Record number |
| `Store ID` | Store that made the sale (76 stores) |
| `Total Price` | Price the product was actually sold at |
| `Base Price` | Regular price of the product |
| `Units Sold` | Number of units sold (target) |

The data has 150,150 rows and 1 null value (in `Total Price`), which is removed. About 25% of the rows were sold below their base price (a discount).

## Getting started
1. Install Python 3.9+ and the libraries:
   ```
   pip install pandas numpy scikit-learn plotly matplotlib jupyter
   ```
2. Clone or download this repository.
3. No manual download is needed. The notebook loads the data from the URL above. If you are offline, save `demand.csv` next to the notebook and it is used instead.

## How to run and test
1. Start Jupyter: `jupyter notebook`
2. Open `Product_Demand_Prediction.ipynb`.
3. Choose **Kernel > Restart & Run All**.

The notebook prints the scores and the example prediction, saves the plots to `images/`, and writes the final numbers to `results.txt`. To test other cases, change the values in the "Predict for a given example" cell.

## Libraries and why
| Library | Used for |
|---|---|
| `pandas` | Loading the CSV, checking and dropping nulls |
| `numpy` | Numeric helpers (e.g. picking the best depth) |
| `plotly.express` | Interactive scatter, line and bar charts in the notebook |
| `matplotlib` | Saving the same charts as PNG files for this README |
| `sklearn.model_selection` | `train_test_split` (80/20 split) and `cross_val_score` |
| `sklearn.tree.DecisionTreeRegressor` | The model |
| `sklearn.linear_model.LinearRegression` | Baseline to compare against |
| `sklearn.metrics.mean_absolute_error` | Error in units, easier to read than R² |

## Steps and outputs
**1. Visualize.** Price against units sold. Sales jump sharply at some price points, and the relationship is not a straight line.

![Total Price vs Units Sold](images/total_price_vs_units.png)
![Discount % vs Units Sold](images/discount_vs_units.png)

**2. Check nulls.** One null in `Total Price`; that row is dropped (150,149 rows left).

**3. Split.** 80% train (120,119 rows) and 20% test (30,030 rows), `random_state=42`.

**4. Train.** An unlimited tree reaches train R² 0.594 but test R² only 0.376, so it overfits. I tried depths 1 to 20 using 5-fold cross-validation on the training data only (the test set stays untouched) and picked `max_depth=11`.

![R2 vs depth](images/depth_vs_score.png)

**5. Evaluate** on the test set (see results below).

## Results
| Model | Train R² | Test R² | Test MAE |
|---|---|---|---|
| `DecisionTreeRegressor` (max_depth=11) | 0.483 | **0.436** | 25.2 units |
| `DecisionTreeRegressor` (no limit) | 0.594 | 0.376 | n/a |
| `LinearRegression` (baseline) | n/a | 0.149 | 32.5 units |
| Always predict the average | n/a | n/a | 34.9 units |

**Accuracy (R²) is 0.436 on unseen data.** The tree explains about 44% of the variation in units sold and is off by about 25 units on average.

**Example prediction:** a product with base price 110 sold at 90 is predicted to sell about **71 units**.

## Why this model
- **Non-linear relationship:** demand does not change smoothly with price. A decision tree handles jumps and thresholds, and the linear baseline only reaches R² 0.149.
- **Easy to explain:** the tree's rules read like "if price is below X, expect about Y units".
- **Overfitting control:** limiting `max_depth` closed the gap between train and test scores.

## Limitations
- Only two price features are used. Store, season, promotions and competitor prices would likely improve the score a lot.
- Units sold has big outliers (up to 2,876), which lower R².
- With few examples at some price points, predictions are not smooth. For example, the model predicts fewer units at a price of 80 than at 100 for a base price of 110, which is a data sparsity artifact and not a real rule. Treat it as an estimate, not a price recommendation.

## Files
- `Product_Demand_Prediction.ipynb`: the notebook
- `results.txt`: saved accuracy and example prediction
- `images/`: plots used in this README
