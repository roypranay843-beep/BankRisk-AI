"""Build an offline HTML report using aggregate tables only."""

import json, sys
from pathlib import Path
import pandas as pd

root = Path(sys.argv[1] if len(sys.argv) > 1 else "run")


def read(name):
    return pd.read_csv(root / (name + ".csv"))


winner = json.loads((root / "config.json").read_text())["winner"]
data = {
    "winner": winner,
    "n": len(read("evaluation")),
    "events": int(read("evaluation").target.sum()),
    "scores": read("metrics")
    .query("stage=='calibrated'")
    .sort_values("average_precision", ascending=False)
    .to_dict("records"),
    "curve": read("capacity")
    .pivot(index="capacity", columns="model", values="defaults")
    .to_dict("list"),
    "shap": read("xgb_shap").head(6).to_dict("records"),
    "diff": read("difference").iloc[0].to_dict(),
}
html = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>BankRisk AI | Review capacity</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f4f4ef;color:#153435;font:16px/1.5 system-ui,sans-serif}main{max-width:1100px;margin:auto;padding:28px 5%}header,footer,.line{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}header{border-bottom:1px solid #b7ccc5;padding-bottom:16px}small,footer{font-size:13px;color:#496662}.tag{font:700 12px monospace;letter-spacing:1.5px;color:#126758}h1{font:normal clamp(34px,5vw,58px)/1.06 Georgia;margin:30px 0 15px;max-width:780px}h2{font-size:19px;margin:0 0 14px}.box{padding:22px;background:white;border-radius:14px;border:1px solid #dce4e1;margin:16px 0}.hero{background:#103e40;color:white;padding:25px;border:0}.hero small{color:#c2dcda}.hero strong{color:#a8edc7}input{width:100%;accent-color:#90eeae;margin:18px 0;cursor:pointer}.stats,.grid{display:grid;gap:14px;grid-template-columns:repeat(4,1fr)}.grid{grid-template-columns:1.25fr 1fr}.stats b{display:block;font-size:clamp(22px,3.4vw,36px);font-weight:600}table{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums}td,th{padding:7px 4px;text-align:right;border-bottom:1px solid #e4edeb}td:first-child,th:first-child{text-align:left}tr.active{background:#d9f4e6;color:#03533f;font-weight:700}.bar{background:#e6efea;height:7px;border-radius:5px;margin:4px 0 11px}.bar i{display:block;background:#16836f;height:100%;border-radius:5px}footer{border-top:1px solid #b7ccc5;padding-top:12px}a{color:inherit}p{max-width:850px}select{padding:7px;border-radius:6px;font:inherit} @media(max-width:780px){.grid{display:block}.stats{grid-template-columns:1fr 1fr}.box{padding:14px}td,th{font-size:12px}} </style>
<main><header><b>BankRisk AI</b><div class="tag">PRANAY ROY &nbsp; / &nbsp; MODEL EVALUATION</div></header>
<h1>How many defaults could a review team identify?</h1>
<p>Rank accounts by predicted default probability, then move the slider to change how many the team can review. Each result uses the same 4,500 historical test accounts.</p>
<section class="box hero"><div class="line"><label for="model">Risk model &nbsp; <select id="model"></select></label><label for="cap">Review capacity &nbsp; <strong id="percent"></strong></label></div>
<input type="range" min="1" max="50" value="10" id="cap"><div class="stats" aria-live="polite" id="stats"></div><p id="summary"></p><small>Lift compares the default rate among reviewed accounts with the test population rate. A flagged default does not mean a loss was prevented.</small></section>
<div class="grid"><section class="box"><h2>Test performance</h2><table><thead><tr><th>Model</th><th>ROC-AUC</th><th>Avg. precision</th><th>Found</th></tr></thead><tbody id="rows"></tbody></table><p><small id="note"></small></p></section>
<section class="box"><h2>What influenced XGBoost?</h2><div id="bars"></div><small>Mean absolute SHAP value on the raw model score. These contributions show associations, without establishing a cause.</small><h2 style="margin-top:24px">Does uncertainty help?</h2><p id="delta"></p><small>Fixed 10% capacity. This separate simulation assumes 45% severity, 30% prevention and NT$100 per review. The 95% interval uses 500 paired resamples.</small></section></div>
<footer><span>Taiwan · 2005 · Historical study only</span><a href="https://doi.org/10.24432/C55S3H">I. Yeh · UCI data · CC BY 4.0</a></footer></main>
<script>
const d=DATA_JSON,$=id=>document.getElementById(id),fmt=x=>x.toFixed(3),pct=x=>(100*x).toFixed(1)+'%',money=x=>Math.round(x).toLocaleString('en-US');
$('model').innerHTML=d.scores.map(m=>'<option>'+m.model+'</option>').join('');
$('model').value=d.winner;
function update(){
let name=$('model').value,k=+$('cap').value,n=Math.floor(k*d.n/100),hits=d.curve[name][k-1];
$('percent').textContent=k+'%';
$('stats').innerHTML=[['Reviews',n],['Defaults found',hits],['Precision',pct(hits/n)],['Recall',pct(hits/d.events)]].map(a=>'<div><small>'+a[0]+'</small><b>'+a[1]+'</b></div>').join('');
$('summary').textContent=name+' finds '+hits+' of '+d.events+' defaults. That is '+(hits/n*d.n/d.events).toFixed(2)+'× the expected yield of random review. '+(d.events-hits)+' defaults remain outside the queue.';
$('rows').innerHTML=d.scores.map(m=>'<tr class="'+(m.model===name?'active':'')+'"><td>'+m.model+'</td><td>'+m.auc.toFixed(4)+'</td><td>'+m.average_precision.toFixed(4)+'</td><td>'+d.curve[m.model][k-1]+'</td></tr>').join('');
}
$('model').onchange=update;$('cap').oninput=update;update();
$('note').textContent=d.winner+' led on validation average precision. The table is sorted by test average precision. These test accounts also appeared in a previous benchmark.';
const labels={BILL_AMT1:"Latest bill",PAY_0:'Most recent repayment status',worst_status:'Worst status',delay_months:'Months with a delay',repeated_delay:'Months with status ≥ 2',min_payment:'Minimum payment',payment_mean:'Average payment',recent_utilization:'Latest utilisation'};
$('bars').innerHTML=d.shap.map(a=>'<div class="line"><small>'+(labels[a.feature]||a.feature)+'</small><b>'+fmt(a.mean_abs_shap)+'</b></div><div class="bar"><i style="width:'+100*a.mean_abs_shap/d.shap[0].mean_abs_shap+'%"></i></div>').join('');
$('delta').textContent='Adding dropout spread to the hybrid loss ranking changed simulated benefit by NT$'+money(d.diff.delta)+'. The interval ran from NT$'+money(d.diff.low)+' to NT$'+money(d.diff.high)+'. '+(d.diff.low<=0&&d.diff.high>=0?'The gain is inconclusive.':'');
</script></html>"""
Path("BankRiskAI_Report.html").write_text(
    html.replace("DATA_JSON", json.dumps(data, allow_nan=False)), encoding="utf-8"
)
