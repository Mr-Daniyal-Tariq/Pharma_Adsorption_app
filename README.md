# Adsorption Capacity Predictor (Stage 3)

Streamlit app (frontend + backend in one) that predicts adsorption capacity q (mg/g), removal % and final
concentration Ce for pharmaceutical pollutants. Built from `Ml_model_new.ipynb`.

## Files (put all in the root of one GitHub repo)
- `app.py`
- `requirements.txt`
- your Excel data file (`Pharamaceutical_data_raw.xlsx`), the app finds the first .xlsx automatically

## Run locally
    pip install -r requirements.txt
    streamlit run app.py

## Host on Streamlit Community Cloud (free)
1. Push the three files to a public GitHub repo.
2. Go to share.streamlit.io, sign in with GitHub, click "Create app".
3. Pick the repo, branch `main`, main file `app.py`, then Deploy.
4. Copy the `https://....streamlit.app` link into your submission.
