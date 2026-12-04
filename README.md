# U.S. Treasury Relative Value: 2s10s and the 10-Year

Independent research project analyzing whether the U.S. Treasury curve and the 10-year yield look rich or cheap versus history and simple fair-value models.

**Read the report:** [ust_rv_report.pdf](ust_rv_report.pdf) (2 pages)

## Headline (data as of Dec 2, 2026)
- **2s10s is 21 bp**: flat vs. its 2-year history (z = −1.72) but normal vs. 3- and 5-year windows.
- **The 10-year screens 68 bp cheap vs. a fed funds + breakeven model, but fair (+1 bp) vs. a 2-year yield + breakeven model.** The "cheapness" reflects a market pricing a higher policy path.
- **Call: stay neutral**, with a defined trigger for a DV01-neutral 2s10s steepener.

## Data
Daily FRED series, Jan 2003 – Dec 2026 (5,983 trading days): DGS2, DGS10, DFF, T10YIE.

## Methods
- Rolling 2-year z-score of the 2s10s spread, with window sensitivity (1/2/3/5 years)
- Rolling OLS fair-value models for the 10-year yield
- Diagnostics: Durbin-Watson, Newey-West standard errors, ADF and Engle-Granger tests, residual half-life

## Run it
pip install -r requirements.txt
python ust_rv.py

Rerunning updates all results to the latest available data.

*Student research project. Not investment advice.*
