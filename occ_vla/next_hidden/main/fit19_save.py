"""Re-fit the (19) model exactly as main/train19.py (8 threads, seed 0, mlp, all training episodes) and save it for (21).
Checks that the held-out numbers equal the reported ones before saving."""
import os, sys, json
import numpy as np, torch
torch.set_num_threads(8)
sys.argv = ["train19"]
src = open("main/train19.py").read()
src = src[:src.index("json.dump(dict(kind=kind")]          # stop before train19 writes main/result19.json (bug fixed 2026-11-27)
g = {}
exec(compile(src, "train19", "exec"), g)
assert g["kind"] == "mlp" and abs(g["th"] - 0.0298) < 5e-4, (g["kind"], g["th"])
assert (g["tp"], g["fp"], g["fn"]) == (239, 169, 42), (g["tp"], g["fp"], g["fn"])
torch.manual_seed(0)
X, y = g["X"], g["y"]
mu, sd = X.mean(0), X.std(0) + 1e-6
net = torch.nn.Sequential(torch.nn.Linear(16, 32), torch.nn.ReLU(), torch.nn.Linear(32, 32), torch.nn.ReLU(), torch.nn.Linear(32, 1))
opt = torch.optim.Adam(net.parameters(), lr=1e-2, weight_decay=1e-4)
xt = torch.tensor((X - mu) / sd); yt = torch.tensor(y)[:, None]
for _ in range(400):
    opt.zero_grad(); loss = torch.nn.functional.binary_cross_entropy_with_logits(net(xt), yt); loss.backward(); opt.step()
p = torch.sigmoid(net(torch.tensor((g["Xt"] - mu) / sd))).detach().numpy()[:, 0]
pr = p >= g["th"]; yt2 = g["yt"]
assert (int((pr & yt2).sum()), int((pr & ~yt2).sum())) == (239, 169), "refit differs"
torch.save(dict(state=net.state_dict(), mu=mu, sd=sd, th=float(g["th"]), keys=g["KEYS"]), "main/model19.pt")
print("saved main/model19.pt  th", g["th"])
