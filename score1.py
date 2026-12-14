import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error

df = pd.read_csv('train-test.csv')

# storing the csv data inside a function for three different files:
# Train-Test.csv, Validations.csv, and December.csv
train = pd.read_csv('train-test.csv')
val = pd.read_csv('validation.csv')
dec = pd.read_csv('december-chart-inputs.csv')

# below I created medians for the null columns inside the csv files
# (train-test and validation)
# also converted the str date(columns) inside train-test, validation, and
# december chart inputs.
weight_median = train['weight'].median()
market_index_median = train['market_index'].median()

train['weight'] = train['weight'].fillna(weight_median)
train['market_index'] = train['market_index'].fillna(market_index_median)


val['weight'] = val['weight'].fillna(weight_median)
val['market_index'] = val['market_index'].fillna(market_index_median)

for table in [train, val, dec]:
    dt = pd.to_datetime(table['date'])
    table['month'] = dt.dt.month
    table['day'] = dt.dt.day
    table['day_of_week'] = dt.dt.dayofweek


cat_cols = ['pickup', 'delivery', 'equipment']
for table in [train, val, dec]:
    for col in cat_cols:
        table[col] = table[col].astype('category')


features = [
    'pickup', 'delivery', 'pickup_lat', 'pickup_lon',
    'delivery_lat', 'delivery_lon', 'distance', 'equipment',
    'weight', 'market_index', 'quote_signal',
    'month', 'day', 'day_of_week'
]

# 1. Time-based split: train on Jan-Aug, test on Sep-Oct
train_split = train[train['month'] <= 8]
test_split = train[train['month'] >= 9]

# 2. Train the model on the first 8 months
model = HistGradientBoostingRegressor(categorical_features=cat_cols, random_state=42)
model.fit(train_split[features], train_split['posted_rate'])

# 3. Predict Sep-Oct prices and measure average error in dollars
test_preds = model.predict(test_split[features])
error = mean_absolute_error(test_split['posted_rate'], test_preds)
print(f"Average prediction error (MAE) on Sep-Oct: ${error:.2f}")


# 1. Retrain full model on ALL 48,000 rows (Jan-Oct) and predict validation.csv
full_model = HistGradientBoostingRegressor(categorical_features=cat_cols, random_state=42)
full_model.fit(train[features], train['posted_rate'])

val_output = pd.DataFrame({
    'load_id': val['load_id'],
    'predicted_rate': full_model.predict(val[features])
})
val_output.to_csv('validation_predictions.csv', index=False)

# 2. Train chart model using the 6 columns present in december-chart-inputs.csv
dec_features = ['pickup', 'delivery', 'distance', 'equipment', 'weight', 'month', 'day', 'day_of_week']
dec_model = HistGradientBoostingRegressor(categorical_features=cat_cols, random_state=42)
dec_model.fit(train[dec_features], train['posted_rate'])

dec_output = dec[['pickup', 'delivery', 'distance', 'equipment', 'weight', 'date']].copy()
dec_output['predicted_rate'] = dec_model.predict(dec[dec_features])
dec_output.to_csv('december_predictions.csv', index=False)

print("Saved validation_predictions.csv and december_predictions.csv!")

