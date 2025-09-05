# If Anyone Builds It — Streamlit Dashboard (V2)

A Streamlit app visualizing engagement around the Yudkowsky/Soares book launch tweet, quote tweets, and searched tweets.

## Run Locally

1. Python 3.10+ recommended
2. Install deps:
   `ash
   pip install -r requirements.txt
   `
3. Start app:
   `ash
   streamlit run app.py
   `

## Deploy on Streamlit Community Cloud

1. Push this folder as a GitHub repo (the folder contents should be at the repo root).
2. In Streamlit Cloud: New app → pick your repo → set main file to pp.py.
3. Leave branch as main (or whichever you push), and deploy.

No secrets are required. The app reads preprocessed CSVs from processed_data/:
- 	weets.csv
- eplies.csv
- links.csv
- uthors.csv
- summary.json

## Structure

- pp.py — Streamlit app (V2)
- processed_data/ — Prepared datasets used by the app
- equirements.txt — Minimal dependencies (Streamlit, Pandas, Plotly)

