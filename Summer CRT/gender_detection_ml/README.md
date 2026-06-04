# Gender Detection ML

Simple gender prediction from first names using a scikit-learn pipeline.

## Project structure

- `dataset/gender_dataset.csv`: sample names and gender labels
- `src/train_model.py`: trains and saves the model
- `src/predict.py`: loads the saved model and predicts gender for names
- `model/gender_model.pkl`: serialized trained model

## Usage

1. Install dependencies:
   ```bash
   .venv\Scripts\python.exe -m pip install -r requirements.txt
   ```
2. Train the model:
   ```bash
   .venv\Scripts\python.exe src\train_model.py
   ```
3. Run the web app:
   ```bash
   .venv\Scripts\python.exe app.py
   ```
   Then open http://127.0.0.1:5000 in your browser.
4. Predict gender from command line:
   ```bash
   .venv\Scripts\python.exe src\predict.py Alice Bob
   ```
