"""IGD-GCN: Intent-Aware & Dual-View Disentangled Graph Collaborative Network for GitHub PR Recommendation.

Follows the exact frozen graph, candidate pool, evaluation protocol, and artifact schema of train.py,
while adding three modular GitHub-specific innovations:
  1. Intent-Aware Degree-Sensitive Edge Pruning & Intent-Weighted Multi-hop Propagation.
  2. Viewer (Exploration) vs Contributor (Fork/Issue/PR) Dual-View Disentanglement + Node-Adaptive Role Gate.
  3. L2-Normalized Cosine InfoNCE with configurable negative sampling + Lightweight Fork/Issue Auxiliary Loss.
"""

import argparse
from collections import defaultdict
import hashlib
from itertools import islice
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_json(path: Path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def default_data_dir() -> Path:
    try:
        from storage import DATA

        return Path(DATA)
    except Exception:
        return Path(__file__).resolve().parent / "data"


def build_weighted_adjacency(u, i, nusers, nitems, edge_weight, device):
    """Symmetric weighted-degree normalized bipartite adjacency: D_w^{-1/2} W D_w^{-1/2}."""
    n_total = nusers + nitems
    if len(u) == 0:
        indices = torch.zeros((2, 0), dtype=torch.long, device=device)
        values = torch.zeros((0,), dtype=torch.float32, device=device)
        return torch.sparse_coo_tensor(indices, values, size=(n_total, n_total), device=device).coalesce()
    a = np.concatenate([u, i + nusers]).astype("int64")
    b = np.concatenate([i + nusers, u]).astype("int64")
    w = np.tile(edge_weight.astype("float64"), 2)
    deg = np.bincount(a, weights=w, minlength=n_total)
    deg = np.maximum(deg, 1e-12)
    vals = (w / np.sqrt(deg[a] * deg[b])).astype("float32")
    idx = torch.from_numpy(np.stack([a, b]))
    val = torch.from_numpy(vals)
    return torch.sparse_coo_tensor(idx, val, size=(n_total, n_total), device=device).coalesce()


def compute_intent_score(beh_sel: np.ndarray) -> np.ndarray:
    """Compute per-edge GitHub behavioral intent score alpha_{ui} in [1, 6]."""
    star = (beh_sel[:, 0] > 0).astype(np.float64)
    fork = (beh_sel[:, 1] > 0).astype(np.float64)
    issue = (beh_sel[:, 2] > 0).astype(np.float64)
    pr = (beh_sel[:, 3] > 0).astype(np.float64)
    alpha = star + 2.0 * fork + 3.0 * issue + 5.0 * pr
    return np.clip(alpha, 1.0, 6.0)


def intent_edge_weights(alpha: np.ndarray, gamma_w: float) -> np.ndarray:
    if gamma_w <= 0.0:
        return np.ones(len(alpha), dtype=np.float64)
    return np.power(1.0 + np.log(alpha), gamma_w)


def prune_edges(u, i, alpha, nu, ni, keep_rate, intent_beta, rng, protect_mask=None):
    """Intent-aware degree-sensitive edge pruning: p_keep proportional to alpha^beta / sqrt(d_u * d_i)."""
    n_edges = len(u)
    if n_edges == 0 or keep_rate >= 1.0:
        return np.arange(n_edges, dtype=np.int64)
    if protect_mask is not None and protect_mask.any():
        fixed = np.flatnonzero(protect_mask)
        pool = np.flatnonzero(~protect_mask)
        if len(pool) == 0:
            return np.arange(n_edges, dtype=np.int64)
        keep_count = int(np.ceil(keep_rate * len(pool)))
        if keep_count >= len(pool):
            return np.arange(n_edges, dtype=np.int64)
        deg_u = np.bincount(u, minlength=nu).astype(np.float64)
        deg_i = np.bincount(i, minlength=ni).astype(np.float64)
        prob = np.power(alpha[pool], intent_beta) / np.sqrt(
            np.maximum(deg_u[u[pool]] * deg_i[i[pool]], 1.0)
        )
        prob /= prob.sum()
        sampled = pool[rng.choice(len(pool), size=keep_count, replace=False, p=prob)]
        return np.concatenate([fixed, sampled])

    keep_count = int(np.ceil(keep_rate * n_edges))
    if keep_count >= n_edges:
        return np.arange(n_edges, dtype=np.int64)
    deg_u = np.bincount(u, minlength=nu).astype(np.float64)
    deg_i = np.bincount(i, minlength=ni).astype(np.float64)
    prob = np.power(alpha, intent_beta) / np.sqrt(np.maximum(deg_u[u] * deg_i[i], 1.0))
    prob /= prob.sum()
    return rng.choice(n_edges, size=keep_count, replace=False, p=prob)


class IGDGCN(nn.Module):
    def __init__(
        self,
        nusers: int,
        nitems: int,
        dim: int,
        exp_graph,
        con_graph,
        layers: int,
        con_layers: int,
        dual_view: bool,
        learn_layer_weights: bool,
        cosine_out: bool,
        node_stats: dict,
        gate_mode: str = "full",
        residual_dual: bool = True,
        exp_even_only: bool = False,
        con_even_only: bool = False,
        init_prop_logit: float = -1.5,
        shared_hop_weights: bool = False,
        dual_subspace: bool = False,
        dual_additive: bool = False,
        init_con_scale: float = -2.0,
        con_scale_max: float = 0.5,
    ):
        super().__init__()
        self.nusers = nusers
        self.nitems = nitems
        self.dim = dim
        self.layers = layers
        self.con_layers = con_layers
        self.dual_view = dual_view
        self.learn_layer_weights = learn_layer_weights
        self.cosine_out = cosine_out
        self.gate_mode = gate_mode
        self.residual_dual = residual_dual
        self.exp_even_only = exp_even_only
        self.con_even_only = con_even_only
        self.shared_hop_weights = shared_hop_weights
        self.dual_subspace = dual_subspace
        self.dual_additive = dual_additive
        self.con_scale_max = con_scale_max

        self.initial = nn.Parameter(torch.empty(nusers + nitems, dim))
        nn.init.normal_(self.initial, std=0.05)

        self.exp_graph = exp_graph
        self.con_graph = con_graph

        # Layer aggregation logits (for l = 0..K in single-view, dual-subspace, dual-additive, or non-residual mode)
        n_exp_terms = (layers // 2 + 1) if exp_even_only else (layers + 1)
        self.exp_layer_logits = nn.Parameter(torch.zeros(n_exp_terms))
        if not learn_layer_weights:
            self.exp_layer_logits.requires_grad_(False)

        if dual_view:
            if dual_additive:
                # Dual-View Semantic Contrastive + Bounded Gated Additive Contribution Residual
                n_con_hops = max(con_layers // 2, 1) if con_even_only else max(con_layers, 1)
                self.con_hop_logits = nn.Parameter(torch.zeros(n_con_hops))
                if not learn_layer_weights:
                    self.con_hop_logits.requires_grad_(False)
                self.con_scale = nn.Parameter(torch.tensor(init_con_scale, dtype=torch.float32))
            elif dual_subspace:
                assert dim % 2 == 0, "dual_subspace requires even dim"
                n_con_full = (con_layers // 2 + 1) if con_even_only else (con_layers + 1)
                self.con_layer_logits = nn.Parameter(torch.zeros(n_con_full))
                if not learn_layer_weights:
                    self.con_layer_logits.requires_grad_(False)
            elif residual_dual:
                # Shared ego-vs-neighborhood balance (prevents user/item space mismatch)
                self.prop_logit = nn.Parameter(torch.tensor(init_prop_logit, dtype=torch.float32))
                n_exp_hops = max(layers // 2, 1) if exp_even_only else max(layers, 1)
                self.exp_hop_logits = nn.Parameter(torch.zeros(n_exp_hops))
                n_con_terms = max(con_layers // 2, 1) if con_even_only else max(con_layers, 1)
                self.con_hop_logits = nn.Parameter(torch.zeros(n_con_terms))
                if not learn_layer_weights:
                    self.prop_logit.requires_grad_(False)
                    self.exp_hop_logits.requires_grad_(False)
                    self.con_hop_logits.requires_grad_(False)
            else:
                self.con_layer_logits = nn.Parameter(torch.zeros(con_layers + 1))
                if not learn_layer_weights:
                    self.con_layer_logits.requires_grad_(False)

            # Structural buffers: shape (nusers + nitems,)
            self.register_buffer("log_con_deg", node_stats["log_con_deg"])
            self.register_buffer("con_ratio", node_stats["con_ratio"])
            self.register_buffer("has_con", node_stats["has_con"])

            # Separate structural gate params for users vs items
            self.gate_u_struct = nn.Parameter(torch.tensor([0.5, 0.5, -0.5], dtype=torch.float32))
            self.gate_i_struct = nn.Parameter(torch.tensor([0.5, 0.5, -0.5], dtype=torch.float32))
            if gate_mode == "full":
                g_dim = dim if dual_subspace else (2 * dim)
                self.gate_u_emb = nn.Linear(g_dim, 1, bias=False)
                self.gate_i_emb = nn.Linear(g_dim, 1, bias=False)
                nn.init.zeros_(self.gate_u_emb.weight)
                nn.init.zeros_(self.gate_i_emb.weight)

    def _propagate(self, graph, x, num_layers, logits, even_only: bool = False):
        if num_layers == 0:
            return x
        weights = logits.softmax(0)
        out = weights[0] * x
        cur = x
        w_idx = 1
        for layer_idx in range(1, num_layers + 1):
            cur = torch.sparse.mm(graph, cur)
            if even_only and (layer_idx % 2 != 0):
                continue
            out = out + weights[w_idx] * cur
            w_idx += 1
        return out

    def _propagate_hops(self, graph, x, num_layers, hop_logits, even_only: bool = False):
        """Strictly l=1..K propagated neighborhood embedding (excludes l=0 ego).
        When even_only=True, aggregates only even hops (l=2, 4, ...) to keep User->User
        and Item->Item homophily with zero 1-hop training-edge shortcut leakage.
        """
        if num_layers == 0:
            return torch.zeros_like(x)
        weights = hop_logits.softmax(0)
        out = None
        cur = x
        w_idx = 0
        for hop in range(1, num_layers + 1):
            cur = torch.sparse.mm(graph, cur)
            if even_only and (hop % 2 != 0):
                continue
            term = weights[w_idx] * cur
            out = term if out is None else (out + term)
            w_idx += 1
        return out if out is not None else torch.zeros_like(x)

    def _compute_gate(self, v_con, v_exp):
        nu = self.nusers
        u_struct = (
            self.gate_u_struct[0] * self.log_con_deg[:nu]
            + self.gate_u_struct[1] * self.con_ratio[:nu]
            + self.gate_u_struct[2]
        )
        i_struct = (
            self.gate_i_struct[0] * self.log_con_deg[nu:]
            + self.gate_i_struct[1] * self.con_ratio[nu:]
            + self.gate_i_struct[2]
        )
        if self.gate_mode == "full":
            half = v_con.shape[1]
            wu = self.gate_u_emb.weight.squeeze(0)
            wi = self.gate_i_emb.weight.squeeze(0)
            u_emb = v_con[:nu] @ wu[:half] + v_exp[:nu] @ wu[half:]
            i_emb = v_con[nu:] @ wi[:half] + v_exp[nu:] @ wi[half:]
            u_logit = u_struct + u_emb
            i_logit = i_struct + i_emb
        else:
            u_logit = u_struct
            i_logit = i_struct
        return torch.sigmoid(torch.cat([u_logit, i_logit], dim=0)) * self.has_con

    def forward_views(self):
        x0 = self.initial
        if not self.dual_view:
            e_exp = self._propagate(
                self.exp_graph, x0, self.layers, self.exp_layer_logits, even_only=self.exp_even_only
            )
            e_final = e_exp
            gate = None
            e_con = None
        elif self.dual_additive:
            # Full 64d Intent-Aware Exploration backbone + Node-Gated Bounded Contribution Residual
            e_exp = self._propagate(
                self.exp_graph, x0, self.layers, self.exp_layer_logits, even_only=self.exp_even_only
            )
            h_con = self._propagate_hops(
                self.con_graph, x0, self.con_layers, self.con_hop_logits, even_only=self.con_even_only
            )
            gate = self._compute_gate(h_con, e_exp)
            # Bounded residual scale in [0, con_scale_max] prevents 1-hop shortcut takeover
            scale = self.con_scale_max * torch.sigmoid(self.con_scale)
            e_final = e_exp + (scale * gate).unsqueeze(1) * h_con
            # Contribution view embedding for cross-view semantic contrastive alignment
            e_con = 0.5 * x0 + 0.5 * h_con
        elif self.dual_subspace:
            # Disentangled Dual-Subspace (dim/2 Explorer + dim/2 Contributor = exact dim budget!)
            half = self.dim // 2
            x_exp, x_con = x0[:, :half], x0[:, half:]
            e_exp = self._propagate(
                self.exp_graph, x_exp, self.layers, self.exp_layer_logits, even_only=self.exp_even_only
            )
            con_logits = self.exp_layer_logits if self.shared_hop_weights else self.con_layer_logits
            e_con = self._propagate(
                self.con_graph, x_con, self.con_layers, con_logits, even_only=self.con_even_only
            )
            gate = self._compute_gate(e_con, e_exp)
            # Smooth subspace gating: Star-only nodes (gate=0) use 100% Explorer subspace;
            # Contributors fuse Explorer + Contributor subspaces with zero cross-space interference!
            w_exp = (1.0 - 0.5 * gate).unsqueeze(1)
            w_con = gate.unsqueeze(1)
            e_final = torch.cat([w_exp * e_exp, w_con * e_con], dim=1)
        elif self.residual_dual:
            h_exp = self._propagate_hops(
                self.exp_graph, x0, self.layers, self.exp_hop_logits, even_only=self.exp_even_only
            )
            con_logits = self.exp_hop_logits if self.shared_hop_weights else self.con_hop_logits
            h_con = self._propagate_hops(
                self.con_graph, x0, self.con_layers, con_logits, even_only=self.con_even_only
            )
            gate = self._compute_gate(h_con, h_exp)
            h_fused = (1.0 - gate.unsqueeze(1)) * h_exp + gate.unsqueeze(1) * h_con
            lam = torch.sigmoid(self.prop_logit)
            e_final = (1.0 - lam) * x0 + lam * h_fused
            e_exp, e_con = h_exp, h_con
        else:
            e_exp = self._propagate(self.exp_graph, x0, self.layers, self.exp_layer_logits)
            e_con = self._propagate(self.con_graph, x0, self.con_layers, self.con_layer_logits)
            gate = self._compute_gate(e_con, e_exp)
            e_final = (1.0 - gate.unsqueeze(1)) * e_exp + gate.unsqueeze(1) * e_con

        user, item = e_final[: self.nusers], e_final[self.nusers :]
        if self.cosine_out:
            user = F.normalize(user, p=2, dim=1)
            item = F.normalize(item, p=2, dim=1)
        return user, item, e_exp, e_con, gate

    def forward(self):
        user, item, _, _, _ = self.forward_views()
        return user, item


def grouped(u, i):
    groups = defaultdict(set)
    for user, item in zip(u.tolist(), i.tolist()):
        groups[user].add(item)
    return groups


def target_metrics(recs, relevant):
    result = {}
    for k in (10, 20):
        hits = [int(x in relevant) for x in recs[:k]]
        discount = 1 / np.log2(np.arange(2, k + 2))
        result[f"recall@{k}"] = sum(hits) / len(relevant)
        result[f"ndcg@{k}"] = (
            np.dot(hits, discount[: len(hits)]) / discount[: min(k, len(relevant))].sum()
        )
    return result


def top_items(ranks, k=20):
    if ranks.shape[1] <= k:
        return torch.argsort(ranks, dim=1, descending=True, stable=True)
    values, indices = torch.topk(ranks, k + 1, dim=1, sorted=True)
    candidates = indices[:, :k].sort(dim=1).values
    order = torch.argsort(ranks.gather(1, candidates), dim=1, descending=True, stable=True)
    result = candidates.gather(1, order)
    tied = values[:, k - 1] == values[:, k]
    if tied.any():
        result[tied] = torch.argsort(ranks[tied], dim=1, descending=True, stable=True)[:, :k]
    return result


@torch.no_grad()
def evaluate(model, pop, seen, truth, head, by_user=None, coverage=None):
    if not truth:
        return {"users": 0}
    device = pop.device
    model.eval()
    users, items = model()
    scores = defaultdict(float)
    groups = {
        name: {"users": 0, "targets": 0, "sums": defaultdict(float)} for name in (coverage or {})
    }
    exposed, head_hits, total, tail_users = set(), 0, 0, 0
    keys = sorted(truth)
    free_bytes, _ = torch.cuda.mem_get_info(device)
    block = max(1, min(64, int(0.2 * free_bytes) // max(1, 32 * len(head))))
    for start in range(0, len(keys), block):
        keys_batch = keys[start : start + block]
        ranks = users[keys_batch] @ items.T
        for row, key in enumerate(keys_batch):
            ranks[row, list(seen[key])] = -torch.inf
        top = top_items(ranks).cpu().numpy()
        for key, recs in zip(keys_batch, top):
            recs = [int(x) for x in recs if x not in seen[key]]
            relevant = truth[key]
            local = target_metrics(recs, relevant)
            tail = {x for x in relevant if not head[x]}
            if tail:
                scores["tail_recall@20"] += len(tail.intersection(recs)) / len(tail)
                tail_users += 1
            exposed.update(recs)
            head_hits += int(head[recs].sum()) if recs else 0
            total += len(recs)
            for group, mask in (coverage or {}).items():
                subset = {x for x in relevant if mask[x]}
                if subset:
                    entry = groups[group]
                    entry["users"] += 1
                    entry["targets"] += len(subset)
                    for metric, value in target_metrics(recs, subset).items():
                        entry["sums"][metric] += value
            for name, value in local.items():
                scores[name] += value
            if by_user is not None:
                by_user[key] = local
    return {
        **{k: v / (tail_users if k == "tail_recall@20" else len(keys)) for k, v in scores.items()},
        "users": len(keys),
        "coverage@20": len(exposed) / len(head),
        "head_exposure@20": head_hits / max(total, 1),
        "tail_target_users": tail_users,
        "content_subgroups": {
            name: {
                "users": entry["users"],
                "targets": entry["targets"],
                **{metric: val / entry["users"] for metric, val in entry["sums"].items()},
            }
            for name, entry in groups.items()
        },
    }


@torch.no_grad()
def inspect_model_diagnostics(model, u_pr_mask, i_pr_mask, head):
    """Extract interpretable layer weights and role gate statistics."""
    model.eval()
    _, _, _, _, gate = model.forward_views()
    info = {}
    if model.dual_view and model.dual_additive:
        info["exp_layer_weights"] = [
            round(float(x), 4) for x in model.exp_layer_logits.softmax(0).cpu()
        ]
        info["con_hop_weights"] = [round(float(x), 4) for x in model.con_hop_logits.softmax(0).cpu()]
        info["con_res_scale"] = round(
            float(model.con_scale_max * torch.sigmoid(model.con_scale).cpu()), 4
        )
    elif model.dual_view and model.dual_subspace:
        info["exp_layer_weights"] = [
            round(float(x), 4) for x in model.exp_layer_logits.softmax(0).cpu()
        ]
        con_logits = model.exp_layer_logits if model.shared_hop_weights else model.con_layer_logits
        info["con_layer_weights"] = [round(float(x), 4) for x in con_logits.softmax(0).cpu()]
    elif model.dual_view and model.residual_dual:
        info["prop_lambda"] = round(float(torch.sigmoid(model.prop_logit).cpu()), 4)
        info["exp_hop_weights"] = [round(float(x), 4) for x in model.exp_hop_logits.softmax(0).cpu()]
        con_logits = model.exp_hop_logits if model.shared_hop_weights else model.con_hop_logits
        info["con_hop_weights"] = [round(float(x), 4) for x in con_logits.softmax(0).cpu()]
    else:
        info["exp_layer_weights"] = [
            round(float(x), 4) for x in model.exp_layer_logits.softmax(0).cpu()
        ]
        if model.dual_view:
            info["con_layer_weights"] = [
                round(float(x), 4) for x in model.con_layer_logits.softmax(0).cpu()
            ]
    if model.dual_view and gate is not None:
        g_np = gate.detach().cpu().numpy()
        g_u = g_np[: model.nusers]
        g_i = g_np[model.nusers :]
        has_u = model.has_con[: model.nusers].cpu().numpy() > 0.5
        has_i = model.has_con[model.nusers :].cpu().numpy() > 0.5
        info["gate_stats"] = {
            "user_all_mean": float(g_u.mean()),
            "user_contrib_mean": float(g_u[has_u].mean()) if has_u.any() else 0.0,
            "user_pr_mean": float(g_u[u_pr_mask].mean()) if u_pr_mask.any() else 0.0,
            "item_all_mean": float(g_i.mean()),
            "item_contrib_mean": float(g_i[has_i].mean()) if has_i.any() else 0.0,
            "item_pr_mean": float(g_i[i_pr_mask].mean()) if i_pr_mask.any() else 0.0,
            "item_head_contrib_mean": float(g_i[has_i & head].mean()) if (has_i & head).any() else 0.0,
            "item_tail_contrib_mean": float(g_i[has_i & (~head)].mean())
            if (has_i & (~head)).any()
            else 0.0,
        }
    return info


def sampled_infonce_loss(
    U,
    I,
    u_idx,
    p_idx,
    neg_idx,
    tau: float,
    neg_logq: torch.Tensor = None,
    pos_logq: torch.Tensor = None,
    cosine_inputs: bool = True,
):
    """Memory-efficient Sampled Softmax / InfoNCE with shared batch negatives.

    U[u_idx]: (B, D), I[p_idx]: (B, D), I[neg_idx]: (M, D).
    Masks exact target collisions neg_idx == p_idx.
    """
    u_vec = U[u_idx]
    p_vec = I[p_idx]
    n_vec = I[neg_idx]
    if not cosine_inputs:
        # Dot-product Sampled Softmax (SSM): do NOT force unit norm when cosine_inputs is False
        pass

    pos_logits = (u_vec * p_vec).sum(dim=1, keepdim=True) / tau  # (B, 1)
    neg_logits = (u_vec @ n_vec.T) / tau  # (B, M)
    if neg_logq is not None and pos_logq is not None:
        pos_logits = pos_logits - pos_logq.unsqueeze(1)
        neg_logits = neg_logits - neg_logq.unsqueeze(0)

    # Mask exact target collision in shared negative pool
    collision = p_idx.unsqueeze(1) == neg_idx.unsqueeze(0)
    neg_logits = neg_logits.masked_fill(collision, -1e9)

    logits = torch.cat([pos_logits, neg_logits], dim=1)
    labels = torch.zeros(logits.shape[0], dtype=torch.long, device=logits.device)
    return F.cross_entropy(logits, labels)


def cross_view_cl_loss(e_exp, e_con, node_idx, tau: float = 0.2):
    """InfoNCE alignment between Exploration and Contribution views on shared batch nodes."""
    if len(node_idx) < 2:
        return e_exp.new_tensor(0.0)
    uniq = torch.unique(node_idx)
    if len(uniq) > 1024:
        uniq = uniq[:1024]
    z1 = F.normalize(e_exp[uniq], p=2, dim=1)
    z2 = F.normalize(e_con[uniq], p=2, dim=1)
    sim = (z1 @ z2.T) / tau
    labels = torch.arange(len(uniq), device=z1.device)
    return 0.5 * (F.cross_entropy(sim, labels) + F.cross_entropy(sim.T, labels))


def make_run_name(args) -> str:
    if args.run_name:
        return args.run_name
    parts = [
        "igdgcn",
        f"L{args.layers}",
        f"kr{args.keep_rate:g}",
        f"ib{args.intent_beta:g}",
        f"iw{args.intent_weight:g}",
    ]
    if args.protect_pr:
        parts.append("ppr")
    if args.dual_view:
        parts.append(f"dv{args.con_layers}_krc{args.con_keep_rate:g}_{args.gate_mode}")
    if args.learn_layer_weights:
        parts.append("lw")
    parts.append(args.loss)
    if args.loss == "infonce":
        parts.append(f"t{args.tau:g}_n{args.n_neg}")
        if args.hard_ratio > 0:
            parts.append(f"hr{args.hard_ratio:g}")
        if args.logq_alpha > 0:
            parts.append(f"lq{args.logq_alpha:g}")
    if args.aux_weight > 0:
        parts.append(f"aux{args.aux_weight:g}")
    if args.cl_weight > 0:
        parts.append(f"cl{args.cl_weight:g}")
    parts.append(f"lr{args.lr:g}_s{args.seed}_d{args.dim}")
    return "_".join(parts)


def run(args):
    data_dir = Path(args.data_dir) if args.data_dir else default_data_dir()
    root = data_dir / "datasets" / args.dataset
    meta = load_json(root / "dataset.json")
    g = np.load(root / "graph.npz")

    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    rng = np.random.default_rng(args.seed)
    pruning_rng = np.random.default_rng(np.random.SeedSequence([args.seed, 1]))
    aux_rng = np.random.default_rng(np.random.SeedSequence([args.seed, 2]))

    nu, ni = len(g["users"]), len(g["items"])
    u, i, b, s = g["u"], g["i"], g["beh"], g["split"]
    positive = b[:, 3] > 0
    if meta["target"] == "participation":
        positive |= b[:, 2] > 0
    sel = s == 0

    coverage = {}
    if (root / "features.json").exists():
        if not np.array_equal(np.load(root / "feature_repo_ids.npy"), g["items"]):
            raise ValueError("Content masks do not match the repository mapping")
        masks = np.load(root / "modality_mask.npy")
        coverage = {"archive_text": masks[:, 0]}

    pu, pi = u[sel & positive], i[sel & positive]
    if not len(pu):
        raise ValueError("No training targets")
    seen = grouped(u[sel], i[sel])
    allowed = np.array([len(seen[int(k)]) < ni for k in pu])
    pu, pi = pu[allowed], pi[allowed]

    # Auxiliary Fork/Issue edges (train split, excluding pure-star)
    aux_mask = sel & ((b[:, 1] > 0) | (b[:, 2] > 0)) & (~positive)
    au, ai = u[aux_mask], i[aux_mask]

    star_count = np.bincount(i[sel & (b[:, 0] > 0)], minlength=ni)
    head = np.zeros(ni, dtype=bool)
    head[np.argsort(-star_count, kind="stable")[: int(np.ceil(ni * 0.1))]] = True
    head &= star_count > 0

    pr_count_i = np.bincount(i[positive & sel], minlength=ni)
    pr_count_u = np.bincount(u[positive & sel], minlength=nu)
    pop = torch.tensor(pr_count_i, device=device, dtype=torch.float32)

    # Full exploration edges & intent scores
    u_exp, i_exp = u[sel], i[sel]
    beh_sel = b[sel]
    alpha_exp = compute_intent_score(beh_sel)
    w_exp_full = intent_edge_weights(alpha_exp, args.intent_weight)
    protect_exp = (beh_sel[:, 3] > 0) if args.protect_pr else None
    full_exp_graph = build_weighted_adjacency(u_exp, i_exp, nu, ni, w_exp_full, device)

    # Contribution subgraph (Fork | Issue | PR)
    con_mask = (beh_sel[:, 1] > 0) | (beh_sel[:, 2] > 0) | (beh_sel[:, 3] > 0)
    u_con, i_con = u_exp[con_mask], i_exp[con_mask]
    alpha_con = alpha_exp[con_mask]
    w_con_full = intent_edge_weights(alpha_con, args.intent_weight)
    protect_con = (beh_sel[con_mask, 3] > 0) if args.protect_pr else None
    full_con_graph = (
        build_weighted_adjacency(u_con, i_con, nu, ni, w_con_full, device)
        if args.dual_view
        else None
    )

    # Node role statistics for adaptive gate
    deg_tot_u = np.bincount(u_exp, minlength=nu).astype(np.float32)
    deg_tot_i = np.bincount(i_exp, minlength=ni).astype(np.float32)
    deg_con_u = np.bincount(u_con, minlength=nu).astype(np.float32)
    deg_con_i = np.bincount(i_con, minlength=ni).astype(np.float32)

    deg_tot = np.concatenate([deg_tot_u, deg_tot_i])
    deg_con = np.concatenate([deg_con_u, deg_con_i])
    node_stats = {
        "log_con_deg": torch.tensor(np.log1p(deg_con), dtype=torch.float32, device=device),
        "con_ratio": torch.tensor(deg_con / (deg_tot + 1.0), dtype=torch.float32, device=device),
        "has_con": torch.tensor((deg_con > 0).astype(np.float32), dtype=torch.float32, device=device),
    }

    # Sampling probabilities for mixed active-PR hard negatives (InfoNCE)
    active_pr_items = np.flatnonzero(pr_count_i > 0).astype(np.int64)
    if args.hard_mode == "pr_freq":
        active_pr_prob = pr_count_i[active_pr_items].astype(np.float64)
        active_pr_prob /= active_pr_prob.sum()
    elif args.hard_mode == "pr_sqrt":
        active_pr_prob = np.sqrt(pr_count_i[active_pr_items].astype(np.float64))
        active_pr_prob /= active_pr_prob.sum()
    else:
        # Uniform over active PR repos
        active_pr_prob = np.full(len(active_pr_items), 1.0 / max(len(active_pr_items), 1), dtype=np.float64)

    # Build item sampling distribution q(i) for optional log-Q correction
    q_full = np.full(ni, (1.0 - args.hard_ratio) / ni, dtype=np.float64)
    if args.hard_ratio > 0 and len(active_pr_items) > 0:
        q_full[active_pr_items] += args.hard_ratio * active_pr_prob
    logq_table = (
        torch.tensor(np.log(np.maximum(q_full, 1e-12)) * args.logq_alpha, dtype=torch.float32, device=device)
        if args.logq_alpha > 0
        else None
    )

    cosine_out = args.cosine if args.cosine is not None else (args.loss == "infonce")
    model = IGDGCN(
        nusers=nu,
        nitems=ni,
        dim=args.dim,
        exp_graph=full_exp_graph,
        con_graph=full_con_graph,
        layers=args.layers,
        con_layers=args.con_layers,
        dual_view=args.dual_view,
        learn_layer_weights=args.learn_layer_weights,
        cosine_out=cosine_out,
        node_stats=node_stats,
        gate_mode=args.gate_mode,
        residual_dual=not args.no_residual_dual,
        exp_even_only=args.exp_even_only,
        con_even_only=args.con_even_only,
        init_prop_logit=args.init_prop_logit,
        shared_hop_weights=args.shared_hop_weights,
        dual_subspace=args.dual_subspace,
        dual_additive=args.dual_additive,
        init_con_scale=args.init_con_scale,
        con_scale_max=args.con_scale_max,
    ).to(device)

    run_name = make_run_name(args)
    out = root / "runs" / run_name
    out.mkdir(parents=True, exist_ok=True)

    fingerprint = sha256_file(root / "graph.npz")
    manifest = out / "training.json"

    if args.test or args.export or args.valid_only:
        if manifest.exists() and load_json(manifest)["graph_file_sha256"] != fingerprint:
            raise ValueError("Dataset changed since validation")
    else:
        (out / "completed.json").unlink(missing_ok=True)
        save_json(
            manifest,
            {
                "graph_file_sha256": fingerprint,
                "config": vars(args),
                "run_name": run_name,
                "cosine_out": cosine_out,
                "torch": torch.__version__,
                "device": torch.cuda.get_device_name(device),
            },
        )

    split_id = 2 if args.test else 1
    truth = grouped(u[(s == split_id) & positive], i[(s == split_id) & positive])

    if args.test or args.export or args.valid_only:
        state = torch.load(out / "best.pt", map_location=device, weights_only=True)
        model.load_state_dict(state)

    if args.export:
        with torch.no_grad():
            model.eval()
            user_vectors, item_vectors, _, _, gate = model.forward_views()
            item_deg = np.bincount(i[sel], minlength=ni).astype("int32")
            item_init = model.initial[nu:].detach().cpu().numpy()
            extra = {}
            if gate is not None:
                g_np = gate.detach().cpu().numpy().astype("float32")
                extra["user_gate"] = g_np[:nu]
                extra["item_gate"] = g_np[nu:]
            with TemporaryDirectory(dir=out) as temp:
                path = Path(temp) / "inference.npz"
                np.savez(
                    path,
                    user=user_vectors.cpu().numpy(),
                    item=item_vectors.cpu().numpy(),
                    item_init=item_init,
                    item_deg=item_deg,
                    users=g["users"],
                    items=g["items"],
                    **extra,
                )
                os.replace(path, out / path.name)
        return {"exported": str(out / "inference.npz"), "run_name": run_name}

    clock = time.monotonic()
    u_pr_mask = pr_count_u > 0
    i_pr_mask = pr_count_i > 0

    if args.test or args.valid_only:
        by_user = {} if args.test else None
        result = evaluate(model, pop, seen, truth, head, by_user, coverage)
        result["diagnostics"] = inspect_model_diagnostics(model, u_pr_mask, i_pr_mask, head)
        if args.test:
            user_ids = g["users"]
            save_json(
                out / "test_users.json", {str(int(user_ids[k])): v for k, v in by_user.items()}
            )
        if args.valid_only and (out / "valid.json").exists():
            result = {**load_json(out / "valid.json"), **result}
        save_json(out / ("test.json" if args.test else "valid.json"), result)
        return result

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    best = -1.0
    history = {
        "source": "training",
        "run_name": run_name,
        "graph_file_sha256": fingerprint,
        "epochs": [],
    }
    history_path = out / "epochs.json"
    save_json(history_path, history)

    n_hard = int(round(args.n_neg * args.hard_ratio)) if len(active_pr_items) > 0 else 0
    n_unif = args.n_neg - n_hard
    has_con_t = node_stats["has_con"] > 0.5

    torch.cuda.reset_peak_memory_stats(device)

    for epoch in range(args.epochs):
        # Epoch-level dynamic intent-aware degree-sensitive pruning
        if args.keep_rate < 1.0:
            idx_exp = prune_edges(
                u_exp, i_exp, alpha_exp, nu, ni, args.keep_rate, args.intent_beta, pruning_rng, protect_exp
            )
            model.exp_graph = build_weighted_adjacency(
                u_exp[idx_exp], i_exp[idx_exp], nu, ni, w_exp_full[idx_exp], device
            )
        else:
            model.exp_graph = full_exp_graph

        if args.dual_view:
            if args.con_keep_rate < 1.0:
                idx_con = prune_edges(
                    u_con,
                    i_con,
                    alpha_con,
                    nu,
                    ni,
                    args.con_keep_rate,
                    args.intent_beta * 0.5,
                    pruning_rng,
                    protect_con,
                )
                model.con_graph = build_weighted_adjacency(
                    u_con[idx_con], i_con[idx_con], nu, ni, w_con_full[idx_con], device
                )
            else:
                model.con_graph = full_con_graph

        model.train()
        losses = []
        perm = rng.permutation(len(pu))
        n_batches = (len(pu) + args.batch - 1) // args.batch
        batches = np.array_split(perm, n_batches)

        for batch in batches:
            U, I, e_exp, e_con, _ = model.forward_views()
            a = torch.as_tensor(pu[batch], dtype=torch.long, device=device)
            p = torch.as_tensor(pi[batch], dtype=torch.long, device=device)

            if args.loss == "bpr":
                neg = rng.integers(ni, size=len(batch))
                for j, k in enumerate(pu[batch]):
                    while int(neg[j]) in seen[int(k)]:
                        neg[j] = rng.integers(ni)
                n = torch.as_tensor(neg, dtype=torch.long, device=device)
                main_loss = F.softplus(-(U[a] * (I[p] - I[n])).sum(1)).mean()
                init = model.initial
                reg = (
                    init[a].square().sum() + init[p + nu].square().sum() + init[n + nu].square().sum()
                ) / len(batch)
                loss = main_loss + args.reg * reg
            else:
                parts = []
                if n_unif > 0:
                    parts.append(rng.integers(ni, size=n_unif, dtype=np.int64))
                if n_hard > 0:
                    if args.hard_mode == "pr_uniform":
                        parts.append(
                            active_pr_items[rng.integers(len(active_pr_items), size=n_hard)]
                        )
                    else:
                        parts.append(
                            rng.choice(active_pr_items, size=n_hard, replace=True, p=active_pr_prob)
                        )
                neg_ids = np.concatenate(parts)
                n = torch.as_tensor(neg_ids, dtype=torch.long, device=device)
                pos_lq = logq_table[p] if logq_table is not None else None
                neg_lq = logq_table[n] if logq_table is not None else None
                main_loss = sampled_infonce_loss(
                    U, I, a, p, n, tau=args.tau, neg_logq=neg_lq, pos_logq=pos_lq, cosine_inputs=cosine_out
                )
                init = model.initial
                reg = (
                    init[a].square().sum()
                    + init[p + nu].square().sum()
                    + init[n + nu].square().sum() * (len(batch) / max(len(neg_ids), 1))
                ) / len(batch)
                loss = main_loss + args.reg * reg

            # Auxiliary Fork/Issue multi-behavior loss
            if args.aux_weight > 0.0 and len(au) > 0:
                aux_bs = min(len(batch), len(au))
                aux_sel = aux_rng.integers(len(au), size=aux_bs)
                a_u = torch.as_tensor(au[aux_sel], dtype=torch.long, device=device)
                a_i = torch.as_tensor(ai[aux_sel], dtype=torch.long, device=device)
                if args.loss == "bpr":
                    a_neg = aux_rng.integers(ni, size=aux_bs)
                    a_n = torch.as_tensor(a_neg, dtype=torch.long, device=device)
                    aux_loss = F.softplus(-(U[a_u] * (I[a_i] - I[a_n])).sum(1)).mean()
                else:
                    # Reuse uniform negative sample for auxiliary Fork/Issue pairs
                    aux_neg = torch.as_tensor(
                        aux_rng.integers(ni, size=min(args.n_neg, 512), dtype=np.int64),
                        dtype=torch.long,
                        device=device,
                    )
                    aux_loss = sampled_infonce_loss(
                        U, I, a_u, a_i, aux_neg, tau=args.tau, cosine_inputs=cosine_out
                    )
                loss = loss + args.aux_weight * aux_loss

            # Optional cross-view contrastive alignment
            if args.dual_view and args.cl_weight > 0.0:
                batch_nodes = torch.cat([a, p + nu])
                valid_nodes = batch_nodes[has_con_t[batch_nodes]]
                cl_loss = cross_view_cl_loss(e_exp, e_con, valid_nodes, tau=args.cl_tau)
                loss = loss + args.cl_weight * cl_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.detach().item())

        del U, I, e_exp, e_con, loss
        torch.cuda.empty_cache()

        # Restore full unpruned graphs for clean deterministic evaluation
        model.exp_graph = full_exp_graph
        model.con_graph = full_con_graph

        result = evaluate(model, pop, seen, truth, head, coverage=coverage)
        result.update(
            epoch=epoch + 1,
            loss=float(np.mean(losses)),
            seconds=time.monotonic() - clock,
            peak_cuda_mib=torch.cuda.max_memory_allocated(device) / 2**20,
            diagnostics=inspect_model_diagnostics(model, u_pr_mask, i_pr_mask, head),
        )
        history["epochs"].append(result)
        save_json(history_path, history)
        save_json(out / "latest.json", result)

        if result.get("ndcg@20", -1) > best:
            best = result["ndcg@20"]
            torch.save(model.state_dict(), out / "best.partial")
            os.replace(out / "best.partial", out / "best.pt")
            save_json(out / "valid.json", result)

        print(
            f"[{run_name}] ep={epoch+1:02d}/{args.epochs} "
            f"loss={result['loss']:.4f} ndcg@20={result['ndcg@20']:.5f} "
            f"recall@20={result['recall@20']:.5f} tail={result.get('tail_recall@20', 0):.5f} "
            f"head={result['head_exposure@20']*100:.2f}% ({result['seconds']:.1f}s)",
            flush=True,
        )

    save_json(out / "completed.json", {"epochs": args.epochs, "graph_file_sha256": fingerprint})
    return load_json(out / "valid.json")


def parse_bool_opt(v: str):
    if v.lower() in ("auto", "none"):
        return None
    if v.lower() in ("true", "1", "yes"):
        return True
    if v.lower() in ("false", "0", "no"):
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean option: {v}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dataset")
    p.add_argument("--data-dir", default=None, help="Override dataset root dir (contains datasets/<dataset>)")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--run-name", default=None)

    # Core training budget (apples-to-apples defaults with train.py)
    p.add_argument("--dim", type=int, default=64)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch", type=int, default=2048)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--lr", type=float, default=0.003)
    p.add_argument("--reg", type=float, default=1e-4)

    # Innovation 1: Intent-Aware Pruning + Intent-Weighted Multi-hop
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--keep-rate", type=float, default=0.5)
    p.add_argument("--intent-beta", type=float, default=1.0)
    p.add_argument("--intent-weight", type=float, default=1.0, help="Exponent gamma_w on (1+log(alpha))")
    p.add_argument("--protect-pr", action="store_true")
    p.add_argument("--learn-layer-weights", action="store_true")

    # Innovation 2: Dual-View Disentanglement + Node-Adaptive Role Gate
    p.add_argument("--dual-view", action="store_true")
    p.add_argument("--con-layers", type=int, default=2)
    p.add_argument("--con-keep-rate", type=float, default=0.85)
    p.add_argument("--gate-mode", choices=["full", "struct"], default="full")
    p.add_argument("--no-residual-dual", action="store_true")
    p.add_argument("--exp-even-only", action="store_true", help="Use only even hops (2-hop homophilic) in Exploration view to eliminate 1-hop cross-parity shortcut")
    p.add_argument("--con-even-only", action="store_true", help="Use only even hops (2-hop homophilic) in Contribution view to prevent 1-hop PR shortcut leakage")
    p.add_argument("--init-prop-logit", type=float, default=-1.5)
    p.add_argument("--shared-hop-weights", action="store_true", help="Share hop aggregation weights between Exploration and Contribution views to prevent parity mismatch")
    p.add_argument("--dual-subspace", action="store_true", help="Split dim into disentangled Explorer (dim/2) + Contributor (dim/2) subspaces with zero cross-space interference")
    p.add_argument("--dual-additive", action="store_true", help="Full-dim Exploration backbone + bounded node-gated Contribution residual + semantic CL view")
    p.add_argument("--init-con-scale", type=float, default=-2.0, help="Initial logit for bounded con_scale_max*sigmoid(con_scale) in dual-additive mode")
    p.add_argument("--con-scale-max", type=float, default=0.5)

    # Innovation 3: Cosine InfoNCE + Mixed Active-PR Hard Negatives + Aux Multi-Behavior Loss
    p.add_argument("--loss", choices=["bpr", "infonce"], default="infonce")
    p.add_argument("--cosine", type=parse_bool_opt, default=None)
    p.add_argument("--tau", type=float, default=0.15)
    p.add_argument("--n-neg", type=int, default=1024)
    p.add_argument("--hard-ratio", type=float, default=0.0)
    p.add_argument("--hard-mode", choices=["pr_uniform", "pr_sqrt", "pr_freq"], default="pr_uniform")
    p.add_argument("--logq-alpha", type=float, default=0.0)
    p.add_argument("--aux-weight", type=float, default=0.0)
    p.add_argument("--cl-weight", type=float, default=0.0)
    p.add_argument("--cl-tau", type=float, default=0.2)

    # Modes
    p.add_argument("--test", action="store_true")
    p.add_argument("--valid-only", action="store_true")
    p.add_argument("--export", action="store_true")

    args = p.parse_args()
    out = run(args)
    print(json.dumps(out, ensure_ascii=False))
