"""Compare the strength of contemporaneous and lagged relationships in the saved Mercado Libre analysis."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
import json


def metrics(r):
    if not -1<=r<=1:
        raise ValueError('Invalid correlation')
    return [r,100*r*r]


def analyze():
    cells=json.loads((ROOT/'forecasting_net_prophet.ipynb').read_text())['cells']
    for c in cells:
        for o in c.get('outputs',[]):
            text=''.join(o.get('data',{}).get('text/plain',[]))
            if 'Lagged Search Trends' in text and '1.000000' in text and 'Stock Volatility' in text:
                rows=[]
                for k in ['Stock Volatility','Hourly Stock Return']:
                    line=next(line for line in text.splitlines() if line.startswith(k))
                    values=line[len(k):].split()
                    for label,i in [('Search',0),('Lagged search',2)]:
                        rows.append([label+' / '+k,*metrics(float(values[i]))])
                return rows
    raise ValueError("No saved matrix found")


if __name__ == "__main__":
    from report import publish
    publish(analyze())
