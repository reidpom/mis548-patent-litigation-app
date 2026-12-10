# Which medical patents end up in court?

Demo app for the MIS 548 Deep Learning final project (University of Arizona, Fall 2026): predicting U.S. district court litigation for drug and device patents at grant.

The app reads only frozen, precomputed results in `dashboard/`. Nothing is trained or scored when it runs. It has five steps:

1. Find the lawsuits: share of later-sued patents caught at each review budget, 2011–12 test set
2. What made it work: ranking quality as each kind of information was added
3. Deep vs. linear: gains over a linear model that also reads the claim text
4. One patent: where each model placed a single patent, and what happened to it
5. New patents, 2013–14: the one-time holdout check on 62,000 patents the project had never used

## Run locally

```bash
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

## Deploy on Streamlit Community Cloud

Push this folder to a GitHub repository, then at share.streamlit.io create an app with main file path `app/streamlit_app.py`.

Data: USPTO Patent Litigation Docket Reports, PatentsView, USPTO PatEx, FDA Orange Book.
