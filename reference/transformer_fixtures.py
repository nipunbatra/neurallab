"""PyTorch reference values for the Transformer lab and the sequence models.

Run with:  python reference/transformer_fixtures.py
Writes tests/fixtures/transformer-lm.json, sequences-rnn.json and sequences-gcn.json.
"""
import json, math, pathlib
import numpy as np
import torch
import torch.nn.functional as F

torch.set_default_dtype(torch.float64)
torch.manual_seed(0)
OUT = pathlib.Path(__file__).resolve().parent.parent / "tests" / "fixtures"


def a(x):
    x = x.detach().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)
    return {"shape": list(x.shape), "data": [round(float(v), 12) for v in x.reshape(-1)]}


V, T, B, D, H, FF = 6, 5, 2, 8, 2, 10


def language_model(norm_first):
    """Two causal blocks written out with PyTorch primitives; parameter names follow NeuralLab."""
    P = {"embed/E": torch.randn(V, D) * 0.3, "positions/P": torch.randn(T, D) * 0.2}
    for l in (1, 2):
        for k in "qkvo":
            P[f"block{l}/W{k}"] = torch.randn(D, D) / math.sqrt(D)
            P[f"block{l}/b{k}"] = torch.randn(D) * 0.1
        P[f"block{l}/W1"] = torch.randn(D, FF) / math.sqrt(D)
        P[f"block{l}/b1"] = torch.randn(FF) * 0.1
        P[f"block{l}/W2"] = torch.randn(FF, D) / math.sqrt(FF)
        P[f"block{l}/b2"] = torch.randn(D) * 0.1
        for i in (1, 2):
            P[f"block{l}/gamma{i}"] = 1 + torch.randn(D) * 0.1
            P[f"block{l}/beta{i}"] = torch.randn(D) * 0.1
    if norm_first:
        P["norm/gamma"], P["norm/beta"] = 1 + torch.randn(D) * 0.1, torch.randn(D) * 0.1
    P["logits/W"], P["logits/b"] = torch.randn(D, V) / math.sqrt(D), torch.randn(V) * 0.1
    for p in P.values():
        p.requires_grad_(True)
    x = torch.randint(0, V, (B, T))
    y = torch.randint(0, V, (B, T))
    y[0, 0] = -1

    def ln(t, l, i):
        return F.layer_norm(t, (D,), P[f"block{l}/gamma{i}"], P[f"block{l}/beta{i}"])

    def attn(t, l):
        q, k, v = ((t @ P[f"block{l}/W{n}"] + P[f"block{l}/b{n}"]).view(B, T, H, D // H).transpose(1, 2) for n in "qkv")
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return o.transpose(1, 2).reshape(B, T, D) @ P[f"block{l}/Wo"] + P[f"block{l}/bo"]

    def ffn(t, l):
        return F.gelu(t @ P[f"block{l}/W1"] + P[f"block{l}/b1"]) @ P[f"block{l}/W2"] + P[f"block{l}/b2"]

    h = P["embed/E"][x] + P["positions/P"]
    for l in (1, 2):
        if norm_first:
            h = h + attn(ln(h, l, 1), l)
            h = h + ffn(ln(h, l, 2), l)
        else:
            h = ln(h + attn(h, l), l, 1)
            h = ln(h + ffn(h, l), l, 2)
    if norm_first:
        h = F.layer_norm(h, (D,), P["norm/gamma"], P["norm/beta"])
    z = h @ P["logits/W"] + P["logits/b"]
    loss = F.cross_entropy(z.view(-1, V), y.view(-1), ignore_index=-1)
    loss.backward()
    return {"x": x.view(-1).tolist(), "y": y.view(-1).tolist(), "logits": a(z), "loss": loss.item(),
            "params": {k: a(p) for k, p in P.items()}, "grads": {k: a(p.grad) for k, p in P.items()}}


(OUT / "transformer-lm.json").write_text(json.dumps({
    "V": V, "T": T, "B": B, "D": D, "H": H, "FF": FF, "pre": language_model(True), "post": language_model(False)}))
print("transformer-lm ok")


def recurrent(kind, n=3, steps=7, h=4):
    """torch.nn cells read out by a linear layer; the loss is the mean squared one-step error."""
    cell = {"rnn": torch.nn.RNN, "gru": torch.nn.GRU, "lstm": torch.nn.LSTM}[kind](1, h, batch_first=True)
    head = torch.nn.Linear(h, 1)
    x = torch.randn(n, steps, requires_grad=True)
    y = torch.randn(n)
    out, state = cell(x.unsqueeze(-1))
    out.retain_grad()
    pred = head(out[:, -1])[:, 0]
    loss = ((pred - y) ** 2).mean()
    loss.backward()
    named = {"W": cell.weight_ih_l0, "b": cell.bias_ih_l0, "U": cell.weight_hh_l0, "c": cell.bias_hh_l0, "V": head.weight, "d": head.bias}
    turn = lambda k, t: t.T if k in "WUV" else t
    return {"x": a(x), "y": y.tolist(), "pred": a(pred), "loss": loss.item(), "states": a(out),
            "params": {k: a(turn(k, p)) for k, p in named.items()}, "grads": {k: a(turn(k, p.grad)) for k, p in named.items()}, "dx": a(x.grad)}


(OUT / "sequences-rnn.json").write_text(json.dumps({k: recurrent(k) for k in ("rnn", "gru", "lstm")}))
print("sequences-rnn ok")

import networkx as nx

G = nx.karate_club_graph()
nodes = range(34)
A = torch.zeros(34, 34)
for i, j in G.edges():
    A[i, j] = A[j, i] = 1
A = A + torch.eye(34)
dinv = A.sum(1) ** -0.5
A = dinv[:, None] * A * dinv[None, :]
labels = torch.tensor([0 if G.nodes[i]["club"] == "Mr. Hi" else 1 for i in nodes])
mask = torch.zeros(34, dtype=torch.bool)
mask[[0, 1, 32, 33]] = True
W0, b0 = (torch.randn(34, 5) * 0.4).requires_grad_(True), (torch.randn(5) * 0.1).requires_grad_(True)
W1, b1 = (torch.randn(5, 2) * 0.6).requires_grad_(True), (torch.randn(2) * 0.1).requires_grad_(True)
z = A @ (torch.relu(A @ W0 + b0) @ W1) + b1  # features are the identity, so X W0 = W0
loss = F.cross_entropy(z[mask], labels[mask])
loss.backward()
(OUT / "sequences-gcn.json").write_text(json.dumps({
    "edges": [sorted(e) for e in G.edges()], "labels": labels.tolist(), "mask": mask.tolist(), "adjacency": a(A), "logits": a(z), "loss": loss.item(),
    "params": {"W0": a(W0), "b0": a(b0), "W1": a(W1), "b1": a(b1)}, "grads": {"W0": a(W0.grad), "b0": a(b0.grad), "W1": a(W1.grad), "b1": a(b1.grad)}}))
print("sequences-gcn ok")
