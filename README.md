# Canteen Demand Predictor

A Streamlit web app that predicts how many servings of each food item a canteen
should prepare, based on weekday, weekend/festival flags, expected attendance
and weather.

## Quick start

```bash
# 1. (Recommended) create a virtual environment
python -m venv venv
# Windows: venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the app
streamlit run app.py
```

Then open the URL shown in the terminal (usually http://localhost:8501).

## How to use

1. **Upload & Train** page - upload an .xlsx file with the same columns as
   `canteen_demand_data.xlsx` (Date, Weekday, Is_Weekend, Weather,
   Is_Festival, Attendance, Food_Item, Demand), tune hyperparameters and
   train. The app compares Random Forest vs XGBoost and saves the best
   model to `models/canteen_model.pkl`.
2. **Predict Demand** page - choose day, weather, attendance and festival,
   click Predict, view the bar chart/table and download a CSV.
3. **Model History** page - see all past training runs and metrics.

## Standalone script (optional)

Evaluates the model in `models/canteen_model.pkl` (or trains one if it is
missing), prints sample predictions, and generates plots and a text summary:

```bash
python canteen_predictor.py
```

Run it from the project root folder (it reads `canteen_demand_data.xlsx`).
The generated plots and summary are local outputs and are not tracked by Git.

## Notes

- A pre-trained model is included, so you can predict immediately.
- The included model was serialized with scikit-learn 1.6.1; this version is
  pinned in `requirements.txt` because pickled models are version-sensitive.
- `canteen_demand_data.xlsx` is the sample dataset used for training and
  evaluation. Upload an Excel file with the same columns to train another
  model.
