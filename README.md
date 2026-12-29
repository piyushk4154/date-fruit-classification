# Date Fruit Classification with a Neural Network

A PyTorch neural network that classifies 7 types of date fruit from 34 measured features (shape, colour and texture).

## Dataset

`DateFruit_Dataset.csv` has 898 samples, 34 numeric features and 1 class column.

| Class | Samples |
| --- | --- |
| DOKOL | 204 |
| SAFAVI | 199 |
| ROTANA | 166 |
| DEGLET | 98 |
| SOGAY | 94 |
| IRAQI | 72 |
| BERHI | 65 |

There are no missing values. Always predicting the most common class (DOKOL) would score about 23%.

## Approach

1. Label-encode the class column.
2. Split the data 80/20 into training and test sets (`random_state=42`).
3. Standardise the features.
4. Build a feedforward network: 34 inputs, two hidden layers of 64 neurons with ReLU, and 7 outputs.
5. Train for 100 epochs with cross-entropy loss, the Adam optimiser and batches of 32.
6. Evaluate accuracy on the test set.

## Results

| Test samples | Correct | Accuracy |
| --- | --- | --- |
| 180 | 167 | 92.8% |

## Limitations

- Results come from a single 80/20 split.
- A confusion matrix and a comparison with simpler models are planned.

## Tech stack

Python, PyTorch, Pandas, NumPy, scikit-learn

## How to run

```bash
git clone https://github.com/piyushk4154/date-fruit-classification.git
cd date-fruit-classification
pip install torch pandas numpy scikit-learn jupyter
jupyter notebook
```

Open `ANN_classification.ipynb` and run all cells.

## Author

**Piyush Kushwaha** · [GitHub](https://github.com/piyushk4154) · [LinkedIn](https://www.linkedin.com/in/piyush-kushwaha-836554373/)
