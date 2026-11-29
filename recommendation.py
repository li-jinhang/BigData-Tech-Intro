"""Local, offline recommendation on a frozen graph and an exported checkpoint."""

import sys
from storage import DATA, load_json

sys.path.insert(0, str(DATA / "runtime"))
import duckdb
import numpy as np
from scipy.sparse import csr_matrix


class RecommendationIndex:
    def __init__(self, dataset, run):
        root = DATA / "datasets" / dataset
        with np.load(root / "graph.npz") as archive:
            g = {key: archive[key] for key in ("users", "items", "split", "u", "i", "beh")}
        with np.load(root / "runs" / run / "inference.npz") as archive:
            factors = dict(archive)
        U, I = factors["user"], factors["item"]
        users, items = g["users"], g["items"]
        if (
            len(users) != len(U)
            or len(items) != len(I)
            or ("users" in factors and not np.array_equal(factors["users"], users))
            or ("items" in factors and not np.array_equal(factors["items"], items))
        ):
            raise ValueError("Graph and inference mapping mismatch")
        train = g["split"] == 0
        u, i, b = g["u"][train], g["i"][train], g["beh"][train]
        interactions = csr_matrix(
            (np.ones(len(u), dtype="int32"), (u, i)), shape=(len(users), len(items))
        )
        by_item = interactions.tocsc()
        pop = np.bincount(i[b[:, 3] > 0], minlength=len(items))
        from fetch import hour_key

        hours = int(dataset.split("h_")[0])
        paths = [
            (DATA / "events" / hour_key(h)[:10] / f"{hour_key(h)}.parquet").as_posix()
            for h in range(hours)
        ]
        import pyarrow as pa

        with duckdb.connect(config={"threads": 2}) as db:
            db.register("candidate_items", pa.table({"repo_id": items}))
            db.register("candidate_users", pa.table({"user_id": users}))
            db.read_parquet(paths).create_view("events")
            repo_names = dict(
                db.execute(
                    "select repo_id,arg_max(repo_name,event_time) from events semi join candidate_items using(repo_id) group by repo_id"
                ).fetchall()
            )
            names = dict(
                db.execute(
                    "select user_id,arg_max(username,event_time) from events semi join candidate_users using(user_id) group by user_id"
                ).fetchall()
            )
        self.dataset, self.run, self.hours = dataset, run, hours
        self.users, self.items, self.names = users, items, names
        self.repo_names, self.interactions, self.by_item = repo_names, interactions, by_item
        self.u, self.i, self.b, self.pop = u, i, b, pop
        self.U, self.I = U, I
        source = root / "archive_text_records.json"
        self.texts = (
            {r["repo_id"]: r["text"] for r in load_json(source) if r["text"]}
            if source.is_file()
            else {}
        )

    def recommend(self, uid, mode="personal"):
        users, items = self.users, self.items
        u, i, b, pop = self.u, self.i, self.b, self.pop
        U, I = self.U, self.I
        interactions, by_item, repo_names = self.interactions, self.by_item, self.repo_names
        pos = int(np.searchsorted(users, uid))
        if pos == len(users) or users[pos] != uid:
            raise KeyError(uid)
        if mode not in ("personal", "popular"):
            raise ValueError(mode)
        m = u == pos
        known = i[m]
        scores = I @ U[pos] if mode == "personal" else pop.astype("float64")
        scores[known] = -np.inf
        ranking = np.argsort(-scores, kind="stable")[: min(10, len(items) - len(known))]
        cards = []
        for idx in ranking:
            rid = int(items[idx])
            peers = by_item.indices[by_item.indptr[idx] : by_item.indptr[idx + 1]]
            bridge = None
            if len(peers) and len(known):
                support = np.asarray(interactions[peers][:, known].sum(0)).ravel()
                j = int(support.argmax())
                if support[j]:
                    ref = int(items[known[j]])
                    bridge = {"repo": repo_names.get(ref) or str(ref), "users": int(support[j])}
            cards.append(
                {
                    "id": rid,
                    "name": repo_names.get(rid) or str(rid),
                    "score": float(scores[idx]),
                    "archive_text": self.texts.get(rid, ""),
                    "pr_users": int(pop[idx]),
                    "train_users": len(peers),
                    "bridge": bridge,
                }
            )
        return {"degree": len(known), "behaviors": b[m].sum(0).tolist(), "results": cards}
