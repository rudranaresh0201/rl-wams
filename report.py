"""Exam of a second network, trained from scratch: four players on the same new tables. Reads every eval_*.jsonl under the folders in RUN (separated by :)."""
import json, glob, os; from math import comb, sqrt
R = {}
for d in os.environ.get("RUN", "/kaggle/working/run").split(":"):
    for p in sorted(glob.glob(f"{d}/eval_*.jsonl")):
        for l in open(p): r = json.loads(l); k = (r["kind"], r["seed"]); assert k not in R or R[k]["ok"] == r["ok"], ("same table twice with different results", k); R[k] = r
K = {"trained": "SECOND RL network", "blind": "its blindfolded copy", "code4": "best fixed noise", "original": "random noise"}; S = {k: {s for q, s in R if q == k} for k in K}; T = sorted(set.intersection(*S.values())); n = len(T)
print(f"EXAM: {n} tables finished by all four ({T[0]} to {T[-1]})" if T else "no table finished by all four"); left = {k: len(v) - n for k, v in S.items() if len(v) > n}
if left: print("not counted, table not finished by all:", left)
def band(k): p, z = k / n, 1.96; c = p + z*z/2/n; w = z * sqrt(p*(1-p)/n + z*z/4/n/n); return f"{100*(c-w)/(1+z*z/n):.0f} to {100*(c+w)/(1+z*z/n):.0f}%"
ok = {k: [R[k, s]["ok"] for s in T] for k in K}
if n:
    for k in K: print(f"  {K[k]:22s} {sum(ok[k]):3d}/{n}  ({band(sum(ok[k]))})   first bowl lifted is the right one: {sum(R[k, s]['right_first'] for s in T)}")
    for k in ("original", "code4", "blind"):
        a, b = sum(x and not y for x, y in zip(ok["trained"], ok[k])), sum(y and not x for x, y in zip(ok["trained"], ok[k])); m = a + b; p = min(1, 2 * sum(comb(m, i) for i in range(max(a, b), m + 1)) / 2**m) if m else 1
        print(f"RL against {K[k]}: only RL solved {a}, only the other solved {b}, chance of luck {100*p:.1f}%")
    for k in K: print(f"{k:9s}", "".join(str(int(v)) for v in ok[k]))
    print("network after", {R["trained", s]["version"] for s in T}, "updates")
