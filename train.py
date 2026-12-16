"""CUDA ranking baselines. One frozen graph file and one candidate pool across runs."""

import argparse
from collections import defaultdict
from itertools import islice
import hashlib
import os
import time

import numpy as np
import torch
from torch import nn
from torch.nn.functional import leaky_relu, normalize, softplus

from storage import DATA, load_json, save_json


def adjacency(u, i, nusers, nitems, edge_weight, device):
    a = np.concatenate([u, i + nusers]).astype("int64")
    b = np.concatenate([i + nusers, u]).astype("int64")
    degree = np.bincount(a, minlength=nusers + nitems).clip(1)
    values = np.tile(edge_weight, 2) / np.sqrt(degree[a] * degree[b])
    return torch.sparse_coo_tensor(
        np.stack([a, b]), values.astype("float32"), size=(len(degree), len(degree)), device=device
    ).coalesce()


class Ranker(nn.Module):
    def __init__(self, nusers, nitems, dim, graphs, item_graph):
        super().__init__()
        self.initial = nn.Parameter(torch.empty(nusers + nitems, dim))
        nn.init.normal_(self.initial, std=0.05)
        self.mix = nn.Parameter(torch.zeros(len(graphs)))
        self.graphs, self.item_graph, self.nusers = graphs, item_graph, nusers

    def forward(self):
        x = self.initial
        if self.graphs:
            prop = sum(w * torch.sparse.mm(g, x) for w, g in zip(self.mix.softmax(0), self.graphs))
            x = (x + prop) * 0.5
        user, item = x[: self.nusers], x[self.nusers :]
        if self.item_graph is not None:
            item = item + torch.sparse.mm(self.item_graph, self.initial[self.nusers :])
        return user, item


class NGCF(nn.Module):
    def __init__(self, nusers, nitems, dim, graphs, msg_dropout=0.1):
        super().__init__()
        self.initial = nn.Parameter(torch.empty(nusers + nitems, dim))
        nn.init.normal_(self.initial, std=0.05)
        self.w1 = nn.Linear(dim, dim)
        self.w2 = nn.Linear(dim, dim)
        nn.init.xavier_uniform_(self.w1.weight)
        nn.init.xavier_uniform_(self.w2.weight)
        nn.init.zeros_(self.w1.bias)
        nn.init.zeros_(self.w2.bias)
        self.msg_dropout = nn.Dropout(msg_dropout)
        self.graphs, self.nusers = graphs, nusers

    def forward(self):
        x = self.initial
        side = torch.sparse.mm(self.graphs[0], x)
        sum_emb = leaky_relu(self.w1(x + side), negative_slope=0.2)
        bi_emb = leaky_relu(self.w2(x * side), negative_slope=0.2)
        prop = normalize(self.msg_dropout(sum_emb + bi_emb), p=2, dim=1)
        out = torch.cat([x, prop], dim=1)
        return out[: self.nusers], out[self.nusers :]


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


def top_items(ranks,k=20):
    if ranks.shape[1]<=k:
        return torch.argsort(ranks,dim=1,descending=True,stable=True)
    values,indices=torch.topk(ranks,k+1,dim=1,sorted=True)
    candidates=indices[:,:k].sort(dim=1).values
    order=torch.argsort(ranks.gather(1,candidates),dim=1,descending=True,stable=True)
    result=candidates.gather(1,order)
    # Only a tie across the cutoff requires resolving the full row by repo ID.
    tied=values[:,k-1]==values[:,k]
    if tied.any():
        result[tied]=torch.argsort(ranks[tied],dim=1,descending=True,stable=True)[:,:k]
    return result


@torch.no_grad()
def evaluate(model, pop, seen, truth, head, by_user=None, coverage=None):
    if not truth:
        return {"users": 0}
    device = pop.device
    if model is not None:
        model.eval()
        users, items = model()
    else:
        popular=np.argsort(-pop.cpu().numpy(),kind="stable").tolist()
    scores = defaultdict(float)
    groups = {
        name: {"users": 0, "targets": 0, "sums": defaultdict(float)} for name in (coverage or {})
    }
    exposed, head_hits, total, tail_users = set(), 0, 0, 0
    keys = sorted(truth)
    # Account for scores, sorted indices and sort workspace while keeping the full catalog.
    free_bytes, _ = torch.cuda.mem_get_info(device)
    block = max(1, min(64, int(0.2 * free_bytes) // max(1, 32 * len(head))))
    for start in range(0, len(keys), block):
        keys_batch = keys[start : start + block]
        if model is None:
            top=[list(islice((i for i in popular if i not in seen[key]),20)) for key in keys_batch]
        else:
            ranks=users[keys_batch]@items.T
            for row,key in enumerate(keys_batch):
                ranks[row,list(seen[key])]=-torch.inf
            top=top_items(ranks).cpu().numpy()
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


def run(args):
    root = DATA / "datasets" / args.dataset
    meta = load_json(root / "dataset.json")
    g = np.load(root / "graph.npz")
    device = torch.device("cuda")
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    pruning_rng = np.random.default_rng(np.random.SeedSequence([args.seed, 1]))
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
    if not len(pu):
        raise ValueError("No unobserved training negatives")
    star_count = np.bincount(i[sel & (b[:, 0] > 0)], minlength=ni)
    head = np.zeros(ni, dtype=bool)
    head[np.argsort(-star_count, kind="stable")[: int(np.ceil(ni * 0.1))]] = True
    head &= star_count > 0
    pop = torch.tensor(
        np.bincount(i[positive & sel], minlength=ni), device=device, dtype=torch.float32
    )
    graphs = []
    graph_inputs = []
    graph_protect = []
    if args.model in ("lightgcn", "ngcf", "merged-content"):
        graph_inputs.append((u[sel], i[sel], np.ones(sel.sum())))
        graph_protect.append(b[sel, 3] > 0)
    if args.model in ("multirel", "multirel-content"):
        for behavior in range(4):
            mask = sel & (b[:, behavior] > 0)
            weights = np.ones(mask.sum())
            if behavior == 0:
                weights[head[i[mask]]] = args.gamma
            graph_inputs.append((u[mask], i[mask], weights))
            graph_protect.append(np.full(mask.sum(), behavior == 3, dtype=bool))
    graphs = [adjacency(a, b, nu, ni, w, device) for a, b, w in graph_inputs]
    item_graph = None
    if args.model.endswith("-content"):
        from scipy.sparse import load_npz

        if not (root / "features.json").exists() or not np.array_equal(
            np.load(root / "feature_repo_ids.npy"), g["items"]
        ):
            raise ValueError("Feature bank is incomplete or repository IDs do not match the graph")
        matrix = load_npz(root / f"knn_{args.modality}.npz").tocoo()
        assert matrix.shape == (ni, ni)
        item_graph = torch.sparse_coo_tensor(
            np.stack([matrix.row, matrix.col]),
            matrix.data * args.text_weight,
            matrix.shape,
            device=device,
        ).coalesce()
    if args.model == "pop":
        model = None
    elif args.model == "ngcf":
        model = NGCF(nu, ni, args.dim, graphs, msg_dropout=args.msg_dropout).to(device)
    else:
        model = Ranker(nu, ni, args.dim, graphs, item_graph).to(device)
    out = (
        root
        / "runs"
        / f"{args.model}_{args.modality}_g{args.gamma}_s{args.seed}_d{args.dim}_{args.pruning}"
    )
    if args.pruning != "none" and args.keep_rate != 0.8:
        out = out.with_name(out.name + f"_kr{args.keep_rate:g}")
    if item_graph is not None and args.text_weight != 1.0:
        out = out.with_name(out.name + f"_text{args.text_weight}")
    out.mkdir(parents=True, exist_ok=True)
    with (root / "graph.npz").open("rb") as stream:
        fingerprint = hashlib.file_digest(stream, "sha256").hexdigest()
    manifest = out / "training.json"
    if args.history_only:
        original = load_json(manifest)
        keys = ("dataset", "model", "modality", "gamma", "dim", "seed", "pruning", "epochs", "batch")
        if (original["graph_file_sha256"] != fingerprint
                or any(original["config"][key] != getattr(args, key) for key in keys)
                or original["config"].get("text_weight", 1.0) != args.text_weight):
            raise ValueError("Replay requires the original graph and training configuration")
    elif args.test or args.export or args.valid_only:
        if manifest.exists() and load_json(manifest)["graph_file_sha256"] != fingerprint:
            raise ValueError("Dataset changed since validation")
    else:
        (out / "completed.json").unlink(missing_ok=True)
        save_json(
            manifest,
            {
                "graph_file_sha256": fingerprint,
                "config": vars(args),
                "torch": torch.__version__,
                "device": torch.cuda.get_device_name(),
            },
        )
    split_id = 2 if args.test else 1
    truth = grouped(u[(s == split_id) & positive], i[(s == split_id) & positive])
    if (args.test or args.export or args.valid_only) and model is not None:
        model.load_state_dict(torch.load(out / "best.pt", weights_only=True))
    if args.export:
        from pathlib import Path
        from tempfile import TemporaryDirectory

        with torch.no_grad():
            model.eval()
            user_vectors, item_vectors = model()
            item_deg = np.bincount(i[sel], minlength=ni).astype("int32")
            item_init = model.initial[nu:].detach().cpu().numpy()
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
                )
                os.replace(path, out / path.name)
        return {"exported": str(out / "inference.npz")}
    clock = time.monotonic()
    if args.test or args.valid_only or model is None:
        by_user = {} if args.test else None
        result = evaluate(model, pop, seen, truth, head, by_user, coverage)
        if args.test:
            user_ids = g["users"]
            save_json(
                out / "test_users.json", {str(int(user_ids[k])): v for k, v in by_user.items()}
            )
        if args.valid_only and (out / "valid.json").exists():
            result = {**load_json(out / "valid.json"), **result}
        save_json(out / ("test.json" if args.test else "valid.json"), result)
        if not args.test and not args.valid_only:
            save_json(
                out / "completed.json", {"epochs": args.epochs, "graph_file_sha256": fingerprint}
            )
        return result
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    best = -1.0
    history = {
        "source": "validation_replay" if args.history_only else "training",
        "graph_file_sha256": fingerprint,
        "epochs": [],
    }
    history_path = out / ("replay_epochs.json" if args.history_only else "epochs.json")
    save_json(history_path, history)
    for epoch in range(args.epochs):
        if args.pruning != "none":
            training_graphs = []
            for rel, ((a, b, w), protected) in enumerate(zip(graph_inputs, graph_protect)):
                if args.pruning == "protect-pr":
                    fixed = np.flatnonzero(protected)
                    pool = np.flatnonzero(~protected)
                    if not len(pool):
                        training_graphs.append(graphs[rel])
                        continue
                    keep_count = int(np.ceil(args.keep_rate * len(pool)))
                    if keep_count >= len(pool):
                        training_graphs.append(graphs[rel])
                        continue
                    deg_u = np.bincount(a, minlength=nu).astype(float)
                    deg_i = np.bincount(b, minlength=ni).astype(float)
                    prob = 1.0 / np.sqrt(deg_u[a[pool]] * deg_i[b[pool]])
                    sampled = pool[
                        pruning_rng.choice(len(pool), size=keep_count, replace=False, p=prob / prob.sum())
                    ]
                    idx = np.concatenate([fixed, sampled])
                else:
                    keep_count = int(np.ceil(args.keep_rate * len(a)))
                    if keep_count >= len(a):
                        training_graphs.append(graphs[rel])
                        continue
                    if args.pruning == "random":
                        idx = pruning_rng.choice(len(a), size=keep_count, replace=False)
                    else:
                        prob = 1.0 / np.sqrt(
                            np.bincount(a, minlength=nu)[a].astype(float)
                            * np.bincount(b, minlength=ni)[b]
                        )
                        idx = pruning_rng.choice(
                            len(a), size=keep_count, replace=False, p=prob / prob.sum()
                        )
                training_graphs.append(adjacency(a[idx], b[idx], nu, ni, w[idx], device))
            model.graphs = training_graphs
        model.train()
        losses = []
        for batch in np.array_split(
            rng.permutation(len(pu)), (len(pu) + args.batch - 1) // args.batch
        ):
            neg = rng.integers(ni, size=len(batch))
            for j, k in enumerate(pu[batch]):
                while int(neg[j]) in seen[int(k)]:
                    neg[j] = rng.integers(ni)
            U, I = model()
            a = torch.as_tensor(pu[batch], dtype=torch.long, device=device)
            p = torch.as_tensor(pi[batch], dtype=torch.long, device=device)
            n = torch.as_tensor(neg, dtype=torch.long, device=device)
            loss = softplus(-(U[a] * (I[p] - I[n])).sum(1)).mean()
            init = model.initial
            reg = (
                init[a].square().sum() + init[p + nu].square().sum() + init[n + nu].square().sum()
            ) / len(batch)
            if isinstance(model, NGCF):
                reg = reg + 0.1 * (
                    model.w1.weight.square().sum() + model.w2.weight.square().sum()
                ) / len(batch)
            loss = loss + 1e-4 * reg
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.detach().item())
        del U, I, loss
        torch.cuda.empty_cache()
        model.graphs = graphs
        result = evaluate(model, pop, seen, truth, head, coverage=coverage)
        result.update(
            epoch=epoch + 1,
            loss=float(np.mean(losses)),
            seconds=time.monotonic() - clock,
            peak_cuda_mib=torch.cuda.max_memory_allocated() / 2**20,
        )
        history["epochs"].append(result)
        save_json(history_path, history)
        if args.history_only:
            continue
        save_json(out / "latest.json", result)
        if result.get("ndcg@20", -1) > best:
            best = result["ndcg@20"]
            torch.save(model.state_dict(), out / "best.partial")
            os.replace(out / "best.partial", out / "best.pt")
            save_json(out / "valid.json", result)
    if not args.history_only:
        save_json(out / "completed.json", {"epochs": args.epochs, "graph_file_sha256": fingerprint})
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dataset")
    p.add_argument(
        "--model",
        choices=["pop", "mf", "ngcf", "lightgcn", "multirel", "merged-content", "multirel-content"],
        default="mf",
    )
    p.add_argument("--modality", choices=["none", "text", "both"], default="none")
    p.add_argument("--dim", type=int, default=64)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch", type=int, default=2048)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--gamma", type=float, default=1.0)
    p.add_argument("--text-weight", type=float, default=1.0)
    p.add_argument(
        "--pruning", choices=["none", "random", "uniform-rate", "protect-pr"], default="none"
    )
    p.add_argument("--keep-rate", type=float, default=0.8)
    p.add_argument("--msg-dropout", type=float, default=0.1)
    p.add_argument("--lr", type=float, default=0.003)
    p.add_argument("--test", action="store_true")
    p.add_argument("--valid-only", action="store_true")
    p.add_argument("--history-only", action="store_true", help="Replay training and save only epoch validation history")
    p.add_argument("--export", action="store_true")
    args = p.parse_args()
    if args.history_only and (args.test or args.export or args.valid_only or args.model == "pop"):
        p.error("--history-only requires a trainable model in training mode")
    if args.export and (args.test or args.model == "pop"):
        p.error("--export requires a trained personalized model")
    print(run(args))
