"""Standalone interactive showcase platform for the GitHub Open-Source Recommender.

Completely separated from legacy `serve.py` / `demo.html` and `desktop.py`.
Features:
  1. Live GitHub account recommendation via zero-retrain LightGCN 1-hop Fold-in
  2. Offline / manual repository interest playground (real-time Fold-in)
  3. Historical developer lookup & side-by-side multi-model comparison arena
  4. Real dual-protocol experiment & ablation telemetry dashboard
  5. 720-hour GH Archive big-data engineering audit overview
"""

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

from storage import DATA, PROJECT, load_json

for _rt in (
    DATA / "web_runtime",
    DATA / "runtime",
    PROJECT / "weights_pack" / "web_runtime",
):
    if _rt.is_dir():
        sys.path.insert(0, str(_rt))

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import requests
from fastapi import FastAPI, Header, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel
from scipy.sparse import csr_matrix

DATASET = "720h_random_pr_s42_u0"
MODEL_SPECS = [
    (
        "igd_gcn",
        "IGD-GCN (本文创新模型)",
        "W12_IGDGCN_L3_cmax025_reg1e4_CL005_hard05",
        "意图感知剪枝 + 2-hop 同质贡献双视图 CL + 活跃-PR SSM · 双协议最优",
    ),
    (
        "freedom_0.5",
        "LightGCN + FREEDOM (0.5)",
        "lightgcn_none_g1.0_s42_d64_uniform-rate_kr0.5",
        "随机协议原最强基线 · 强力去热门",
    ),
    (
        "freedom_0.6",
        "LightGCN + FREEDOM (0.6)",
        "lightgcn_none_g1.0_s42_d64_uniform-rate_kr0.6",
        "双协议综合最优 · 去偏与长尾兼顾",
    ),
    (
        "lightgcn_base",
        "LightGCN 原版",
        "lightgcn_none_g1.0_s42_d64_none",
        "无剪枝标准图协同过滤基线",
    ),
    (
        "random_dropedge",
        "LightGCN + Random DropEdge (0.8)",
        "lightgcn_none_g1.0_s42_d64_random",
        "均匀随机丢边对照（验证度敏感去偏收益）",
    ),
    (
        "mf_bpr",
        "MF-BPR",
        "mf_none_g1.0_s42_d64_none",
        "纯矩阵分解基线（无图传播）",
    ),
    (
        "ngcf",
        "NGCF (lr=0.001)",
        "ngcf_none_g1.0_s42_d64_none",
        "含特征变换与非线性的传统图推荐对照",
    ),
]

PRESET_PROFILES = [
    {
        "id": "ai_llm",
        "title": "AI / 大模型工程师",
        "desc": "PyTorch、Transformers、推理框架与智能体生态",
        "repos": [
            "pytorch/pytorch",
            "huggingface/transformers",
            "vllm-project/vllm",
            "langchain-ai/langchain",
            "ollama/ollama",
        ],
    },
    {
        "id": "frontend_web",
        "title": "现代前端 / 全栈开发者",
        "desc": "React、Next.js、TypeScript 与构建工具链",
        "repos": [
            "facebook/react",
            "vercel/next.js",
            "microsoft/TypeScript",
            "vitejs/vite",
            "tailwindlabs/tailwindcss",
        ],
    },
    {
        "id": "systems_rust",
        "title": "系统与基础设施开发者",
        "desc": "Rust、容器编排、高性能数据库与 CLI 工具",
        "repos": [
            "rust-lang/rust",
            "kubernetes/kubernetes",
            "duckdb/duckdb",
            "tokio-rs/tokio",
            "astral-sh/ruff",
        ],
    },
    {
        "id": "data_bigdata",
        "title": "大数据与分布式计算",
        "desc": "Spark、Arrow、流计算与数据工程",
        "repos": [
            "apache/spark",
            "apache/arrow",
            "apache/kafka",
            "apache/flink",
            "ClickHouse/ClickHouse",
        ],
    },
]


def normalize_github_login(raw: str) -> str:
    text = (raw or "").strip()
    if not text:
        return ""
    match = re.match(r"^(?:https?://)?(?:www\.)?github\.com/([A-Za-z0-9-]+)(?:/.*)?$", text, re.I)
    if match:
        return match.group(1)
    return text.lstrip("@").strip("/")


class CustomFoldinRequest(BaseModel):
    repos: list[str]
    model: str = "igd_gcn"
    tail_boost: bool = False
    top_k: int = 12


class StudioEngine:
    def __init__(self, dataset: str = DATASET, data_root: Path | None = None):
        t0 = time.monotonic()
        self.dataset = dataset
        candidates = [data_root] if data_root else [DATA, PROJECT / "weights_pack"]
        chosen_data = None
        for base in candidates:
            if base and (base / "datasets" / dataset / "graph.npz").is_file():
                chosen_data = base
                break
        if chosen_data is None:
            raise FileNotFoundError(
                f"未找到数据集 graph.npz。请将权重包解压至 {PROJECT / 'weights_pack'}，或在 settings.local.json 中配置 data_dir。"
            )
        self.data_root = chosen_data
        self.root = self.data_root / "datasets" / dataset

        self.hours = int(dataset.split("h_")[0])
        with np.load(self.root / "graph.npz") as archive:
            g = {k: archive[k] for k in ("users", "items", "split", "u", "i", "beh")}

        self.users = g["users"]
        self.items = g["items"]
        train = g["split"] == 0
        self.u = g["u"][train]
        self.i = g["i"][train]
        self.b = g["beh"][train]

        n_u, n_i = len(self.users), len(self.items)
        self.interactions = csr_matrix(
            (np.ones(len(self.u), dtype="int32"), (self.u, self.i)),
            shape=(n_u, n_i),
        )
        self.by_item = self.interactions.tocsc()
        self.item_deg = np.bincount(self.i, minlength=n_i).astype("int32")
        self.pop_pr = np.bincount(self.i[self.b[:, 3] > 0], minlength=n_i).astype("int32")
        self.star_deg = np.bincount(self.i[self.b[:, 0] > 0], minlength=n_i).astype("int32")

        head_cut = int(np.ceil(n_i * 0.1))
        self.head_mask = np.zeros(n_i, dtype=bool)
        self.head_mask[np.argsort(-self.star_deg, kind="stable")[:head_cut]] = True
        self.head_mask &= self.star_deg > 0

        self.user_pr_counts = np.bincount(self.u[self.b[:, 3] > 0], minlength=n_u).astype("int32")
        self.user_deg = np.bincount(self.u, minlength=n_u).astype("int32")

        self.repo_names, self.user_names = self._load_catalog_names()
        self.repo_name_list = [self.repo_names.get(int(rid), str(int(rid))) for rid in self.items]
        self.repo_name_lower = [name.lower() for name in self.repo_name_list]
        self.repo_name_to_idx = {name: idx for idx, name in enumerate(self.repo_name_lower)}
        self.repo_search_order = np.argsort(-(self.pop_pr * 5 + self.item_deg), kind="stable")

        self.user_name_list = [self.user_names.get(int(uid), str(int(uid))) for uid in self.users]
        self.user_name_lower = [name.lower() for name in self.user_name_list]
        self.user_name_to_idx = {name: idx for idx, name in enumerate(self.user_name_lower)}
        self.rich_user_indices = np.flatnonzero((self.user_pr_counts >= 2) & (self.user_deg >= 6))
        if not len(self.rich_user_indices):
            self.rich_user_indices = np.arange(n_u)

        text_path = self.root / "archive_text_records.json"
        self.texts = (
            {int(r["repo_id"]): r["text"] for r in load_json(text_path) if r.get("text")}
            if text_path.is_file()
            else {}
        )

        self.model_catalog: dict[str, dict[str, Any]] = {}
        self.models: dict[str, dict[str, Any]] = {}
        self.log_deg_factor = np.power(np.log1p(self.item_deg.astype(np.float32)), 0.25)
        self.tail_penalty = np.power(np.log2(self.item_deg.astype(np.float32) + 2.0), 0.35)
        for key, label, run_dir, desc in MODEL_SPECS:
            cand_paths = [
                self.root / "runs" / run_dir / "inference.npz",
                PROJECT / "weights_pack" / "datasets" / dataset / "runs" / run_dir / "inference.npz",
            ]
            if key == "igd_gcn":
                cand_paths.append(PROJECT / "weights_pack" / "igd_gcn" / "inference.npz")
            inf_path = next((p for p in cand_paths if p.is_file()), None)
            if inf_path is not None:
                self.model_catalog[key] = {
                    "key": key,
                    "label": label,
                    "run": run_dir,
                    "desc": desc,
                    "path": inf_path,
                }

        if not self.model_catalog:
            raise RuntimeError("No exported inference.npz found for StudioEngine")
        self.default_model = (
            "igd_gcn"
            if "igd_gcn" in self.model_catalog
            else (
                "freedom_0.5"
                if "freedom_0.5" in self.model_catalog
                else next(iter(self.model_catalog))
            )
        )
        # Preload only the default model for fast startup & low RAM; other models lazy-load on first selection.
        self._get_model(self.default_model)
        self._github_cache: dict[tuple[str, bool], tuple[float, dict[str, Any]]] = {}
        self.boot_seconds = round(time.monotonic() - t0, 2)

    def _get_model(self, model_key: str) -> dict[str, Any]:
        if model_key in self.models:
            return self.models[model_key]
        meta = self.model_catalog.get(model_key)
        if meta is None:
            raise KeyError(f"Unknown model: {model_key}")
        with np.load(meta["path"]) as data:
            I = data["item"].astype("float32", copy=False)
            I_norm = np.linalg.norm(I, axis=1, keepdims=True).clip(1e-6)
            entry = {
                "key": meta["key"],
                "label": meta["label"],
                "run": meta["run"],
                "desc": meta["desc"],
                "U": data["user"].astype("float32", copy=False),
                "I": I,
                "I_unit": (I / I_norm).astype("float32", copy=False),
                "item_deg": (
                    data["item_deg"].astype("int32", copy=False)
                    if "item_deg" in data
                    else self.item_deg
                ),
                "exact_foldin": True,
            }
        self.models[model_key] = entry
        return entry

    def _load_catalog_names(self) -> tuple[dict[int, str], dict[int, str]]:
        repo_cache = self.root / "studio_repos.parquet"
        user_cache = self.root / "studio_users.parquet"
        if repo_cache.is_file() and user_cache.is_file():
            rt = pq.read_table(repo_cache)
            ut = pq.read_table(user_cache)
            return (
                dict(zip(rt["repo_id"].to_pylist(), rt["repo_name"].to_pylist())),
                dict(zip(ut["user_id"].to_pylist(), ut["username"].to_pylist())),
            )

        import duckdb
        from fetch import hour_key

        paths = [
            (self.data_root / "events" / hour_key(h)[:10] / f"{hour_key(h)}.parquet").as_posix()
            for h in range(self.hours)
        ]
        with duckdb.connect(config={"threads": 4}) as db:
            db.register("candidate_items", pa.table({"repo_id": self.items}))
            db.register("candidate_users", pa.table({"user_id": self.users}))
            db.read_parquet(paths).create_view("events")
            repo_rows = db.execute(
                "select repo_id, arg_max(repo_name, event_time) as repo_name "
                "from events semi join candidate_items using(repo_id) group by repo_id"
            ).fetchall()
            user_rows = db.execute(
                "select user_id, arg_max(username, event_time) as username "
                "from events semi join candidate_users using(user_id) group by user_id"
            ).fetchall()

        repo_table = pa.table(
            {
                "repo_id": pa.array([r[0] for r in repo_rows], type=pa.int64()),
                "repo_name": pa.array([r[1] for r in repo_rows], type=pa.string()),
            }
        )
        user_table = pa.table(
            {
                "user_id": pa.array([r[0] for r in user_rows], type=pa.int64()),
                "username": pa.array([r[1] for r in user_rows], type=pa.string()),
            }
        )
        tmp_r = repo_cache.with_suffix(".partial")
        tmp_u = user_cache.with_suffix(".partial")
        pq.write_table(repo_table, tmp_r, compression="zstd")
        pq.write_table(user_table, tmp_u, compression="zstd")
        os.replace(tmp_r, repo_cache)
        os.replace(tmp_u, user_cache)
        return dict(repo_rows), dict(user_rows)

    def resolve_repo(self, repo_id: int | None = None, full_name: str | None = None) -> int | None:
        if repo_id is not None:
            pos = int(np.searchsorted(self.items, repo_id))
            if pos < len(self.items) and int(self.items[pos]) == int(repo_id):
                return pos
        if full_name:
            idx = self.repo_name_to_idx.get(full_name.strip().lower())
            if idx is not None:
                return idx
        return None

    def _build_cards(
        self,
        ranking: np.ndarray,
        scores: np.ndarray,
        known_indices: np.ndarray,
        reason_mode: str = "personal",
    ) -> list[dict[str, Any]]:
        cards = []
        known_arr = np.asarray(known_indices, dtype=np.int64)
        known_deg = np.maximum(self.item_deg[known_arr].astype(np.float64), 1.0) if len(known_arr) else np.array([])
        top_score = float(scores[ranking[0]]) if len(ranking) else 1.0
        bot_score = float(scores[ranking[-1]]) if len(ranking) > 1 else 0.0
        span = max(top_score - bot_score, 1e-6)

        for rank_idx, idx in enumerate(ranking, 1):
            idx = int(idx)
            rid = int(self.items[idx])
            peers = self.by_item.indices[self.by_item.indptr[idx] : self.by_item.indptr[idx + 1]]
            bridges = []
            if reason_mode != "popular" and len(peers) and len(known_arr):
                support = np.asarray(self.interactions[peers][:, known_arr].sum(0)).ravel()
                nonzero = np.flatnonzero(support > 0)
                if len(nonzero):
                    # Specificity-aware ranking avoids mega-hubs (e.g. dify/ollama) monopolizing every explanation.
                    specificity = support[nonzero] / np.power(known_deg[nonzero] + 15.0, 0.55)
                    best_order = nonzero[np.argsort(-specificity, kind="stable")[:2]]
                    for j in best_order:
                        b_idx = int(known_arr[j])
                        bridges.append(
                            {
                                "repo_id": int(self.items[b_idx]),
                                "repo": self.repo_name_list[b_idx],
                                "users": int(support[j]),
                            }
                        )
            bridge = bridges[0] if bridges else None
            name = self.repo_name_list[idx]
            rel_match = round(
                min(100.0, max(18.0, 42.0 + 58.0 * (float(scores[idx]) - bot_score) / span)), 1
            )
            cards.append(
                {
                    "rank": rank_idx,
                    "id": rid,
                    "name": name,
                    "url": f"https://github.com/{name}" if "/" in name else "",
                    "score": float(scores[idx]),
                    "match_pct": rel_match,
                    "train_users": int(self.item_deg[idx]),
                    "pr_users": int(self.pop_pr[idx]),
                    "star_users": int(self.star_deg[idx]),
                    "is_head": bool(self.head_mask[idx]),
                    "archive_text": self.texts.get(rid, ""),
                    "reason_type": "popular" if reason_mode == "popular" else ("bridge" if bridge else "embedding"),
                    "bridge": bridge,
                    "bridges": bridges,
                }
            )
        return cards

    def _top_k_indices(self, scores: np.ndarray, known: np.ndarray, top_k: int) -> np.ndarray:
        masked = scores.astype("float64", copy=True)
        if len(known):
            masked[known] = -np.inf
        k = max(1, min(top_k, len(masked) - len(known)))
        if k >= len(masked):
            return np.argsort(-masked, kind="stable")[:k]
        part = np.argpartition(-masked, k - 1)[:k]
        order = np.argsort(-masked[part], kind="stable")
        return part[order]

    def foldin_recommend(
        self,
        seed_weights: dict[int, float],
        model_key: str,
        tail_boost: bool = False,
        top_k: int = 12,
    ) -> dict[str, Any]:
        if model_key not in self.model_catalog:
            raise KeyError(f"Unknown model: {model_key}")
        if not seed_weights:
            raise ValueError("At least one matched repository is required for Fold-in inference")
        t0 = time.monotonic()
        m = self._get_model(model_key)
        indices = np.array(list(seed_weights.keys()), dtype=np.int64)
        weights = np.array([seed_weights[int(idx)] for idx in indices], dtype=np.float32)

        deg = np.maximum(m["item_deg"][indices].astype(np.float32), 1.0)
        # Reliability-weighted cosine Fold-in: suppresses deg=1 untrained noise while avoiding hub domination.
        rel = weights * np.log1p(deg) / np.sqrt(deg + 10.0)
        u_vec = (rel[:, None] * m["I_unit"][indices]).sum(axis=0)
        u_vec /= max(float(np.linalg.norm(u_vec)), 1e-6)

        scores = (m["I_unit"] @ u_vec) * self.log_deg_factor
        if tail_boost:
            scores = scores / self.tail_penalty

        ranking = self._top_k_indices(scores, indices, top_k)
        cards = self._build_cards(ranking, scores, indices)
        return {
            "model": model_key,
            "model_label": m["label"],
            "exact_foldin": m["exact_foldin"],
            "tail_boost": tail_boost,
            "latency_ms": round((time.monotonic() - t0) * 1000, 1),
            "head_ratio": round(sum(1 for c in cards if c["is_head"]) / max(len(cards), 1), 4),
            "results": cards,
        }

    def historical_recommend(
        self,
        user_idx: int,
        model_key: str,
        top_k: int = 10,
        tail_boost: bool = False,
    ) -> dict[str, Any]:
        t0 = time.monotonic()
        mask = self.u == user_idx
        known = self.i[mask]
        if model_key == "popular":
            scores = self.pop_pr.astype("float64")
            label = "PR 热门基线"
        else:
            if model_key not in self.model_catalog:
                raise KeyError(f"Unknown model: {model_key}")
            m = self._get_model(model_key)
            scores = m["I"] @ m["U"][user_idx]
            if tail_boost:
                penalty = np.power(np.log2(self.item_deg.astype(np.float32) + 2.0), 0.35)
                scores = scores / penalty
            label = m["label"]
        ranking = self._top_k_indices(scores, known, top_k)
        cards = self._build_cards(
            ranking,
            scores,
            known,
            reason_mode="popular" if model_key == "popular" else "personal",
        )
        return {
            "model": model_key,
            "model_label": label,
            "latency_ms": round((time.monotonic() - t0) * 1000, 1),
            "head_ratio": round(sum(1 for c in cards if c["is_head"]) / max(len(cards), 1), 4),
            "results": cards,
        }

    def historical_profile(self, user_idx: int) -> dict[str, Any]:
        mask = self.u == user_idx
        known = self.i[mask]
        beh = self.b[mask]
        order = np.argsort(-(beh[:, 3] * 100 + beh[:, 2] * 20 + beh[:, 1] * 5 + beh[:, 0]), kind="stable")
        sample_repos = []
        for pos in order[:14]:
            item_idx = int(known[pos])
            row_b = beh[pos]
            tags = [
                name
                for name, flag in zip(("PR", "Issue", "Fork", "Star"), (row_b[3], row_b[2], row_b[1], row_b[0]))
                if flag > 0
            ]
            sample_repos.append(
                {
                    "id": int(self.items[item_idx]),
                    "name": self.repo_name_list[item_idx],
                    "tags": tags,
                }
            )
        return {
            "user_id": int(self.users[user_idx]),
            "username": self.user_name_list[user_idx],
            "degree": int(len(known)),
            "behaviors": {
                "star": int(beh[:, 0].sum()),
                "fork": int(beh[:, 1].sum()),
                "issue": int(beh[:, 2].sum()),
                "pr": int(beh[:, 3].sum()),
            },
            "sample_repos": sample_repos,
        }

    def fetch_github_account(self, login: str, token: str | None = None) -> dict[str, Any]:
        clean_login = normalize_github_login(login)
        if not clean_login:
            raise ValueError("请输入有效的 GitHub 用户名或主页链接")
        cache_key = (clean_login.lower(), bool(token))
        cached = self._github_cache.get(cache_key)
        if cached and time.monotonic() - cached[0] < 600:
            return cached[1]

        headers = {
            "Accept": "application/vnd.github+json",
            "User-Agent": "GitHubRec-Studio/1.0",
        }
        if token and token.strip():
            headers["Authorization"] = f"Bearer {token.strip()}"

        session = requests.Session()
        session.headers.update(headers)
        rate_info = {"remaining": None, "limit": None}

        def api_get(url: str, params: dict[str, Any] | None = None):
            resp = session.get(url, params=params, timeout=10)
            if "X-RateLimit-Remaining" in resp.headers:
                rate_info["remaining"] = int(resp.headers["X-RateLimit-Remaining"])
                rate_info["limit"] = int(resp.headers.get("X-RateLimit-Limit", 60))
            return resp

        prof_resp = api_get(f"https://api.github.com/users/{clean_login}")
        if prof_resp.status_code == 404:
            raise LookupError(f"GitHub 上找不到用户 `{clean_login}`")
        if prof_resp.status_code == 403 and rate_info["remaining"] == 0:
            raise PermissionError(
                "GitHub 公开 API 匿名额度（60次/小时）已用完，请在高级选项填入只读 GitHub Token 或稍后再试。"
            )
        if not prof_resp.ok:
            raise RuntimeError(f"GitHub API 请求失败（HTTP {prof_resp.status_code}）")
        profile = prof_resp.json()

        collected: dict[str, dict[str, Any]] = {}

        def add_repo(repo_id: int | None, full_name: str | None, source: str, weight: float, desc: str = ""):
            if not full_name:
                return
            key = full_name.lower()
            cur = collected.get(key)
            if cur is None:
                collected[key] = {
                    "repo_id": repo_id,
                    "full_name": full_name,
                    "sources": [source],
                    "weight": weight,
                    "description": desc or "",
                }
            else:
                if source not in cur["sources"]:
                    cur["sources"].append(source)
                cur["weight"] = min(6.0, max(cur["weight"], weight) + 0.5)
                if not cur["repo_id"] and repo_id:
                    cur["repo_id"] = repo_id

        # 1) Starred repositories (up to 200 most recently starred)
        for page in (1, 2):
            r = api_get(
                f"https://api.github.com/users/{clean_login}/starred",
                params={"per_page": 100, "page": page},
            )
            if not r.ok:
                break
            batch = r.json()
            if not isinstance(batch, list) or not batch:
                break
            for item in batch:
                add_repo(item.get("id"), item.get("full_name"), "Star", 1.0, item.get("description") or "")
            if len(batch) < 100:
                break

        # 2) Public repositories (owned & forked)
        r = api_get(
            f"https://api.github.com/users/{clean_login}/repos",
            params={"per_page": 100, "sort": "updated", "type": "owner"},
        )
        if r.ok and isinstance(r.json(), list):
            for item in r.json():
                is_fork = bool(item.get("fork"))
                add_repo(
                    item.get("id"),
                    item.get("full_name"),
                    "Fork" if is_fork else "Own",
                    2.0,
                    item.get("description") or "",
                )

        # 3) Recent public events (PR / Issue / Fork / Watch)
        r = api_get(
            f"https://api.github.com/users/{clean_login}/events/public",
            params={"per_page": 100},
        )
        event_weights = {
            "PullRequestEvent": ("PR", 5.0),
            "IssuesEvent": ("Issue", 3.0),
            "ForkEvent": ("Fork", 2.0),
            "WatchEvent": ("Star", 1.0),
        }
        if r.ok and isinstance(r.json(), list):
            for ev in r.json():
                meta = event_weights.get(ev.get("type", ""))
                repo = ev.get("repo") or {}
                if meta and repo.get("name"):
                    add_repo(repo.get("id"), repo.get("name"), f"近期{meta[0]}", meta[1])

        matched = []
        unmatched_sample = []
        seed_weights: dict[int, float] = {}
        for info in collected.values():
            idx = self.resolve_repo(info["repo_id"], info["full_name"])
            if idx is not None:
                seed_weights[idx] = max(seed_weights.get(idx, 0.0), float(info["weight"]))
                matched.append(
                    {
                        "item_idx": idx,
                        "repo_id": int(self.items[idx]),
                        "name": self.repo_name_list[idx],
                        "sources": info["sources"],
                        "weight": round(float(info["weight"]), 2),
                        "train_users": int(self.item_deg[idx]),
                        "pr_users": int(self.pop_pr[idx]),
                    }
                )
            elif len(unmatched_sample) < 8:
                unmatched_sample.append(info["full_name"])

        matched.sort(key=lambda x: (-x["weight"], -x["train_users"]))

        hist_idx = self.user_name_to_idx.get(clean_login.lower())
        if hist_idx is None and profile.get("id") is not None:
            pos = int(np.searchsorted(self.users, int(profile["id"])))
            if pos < len(self.users) and int(self.users[pos]) == int(profile["id"]):
                hist_idx = pos

        payload = {
            "profile": {
                "login": profile.get("login", clean_login),
                "name": profile.get("name") or profile.get("login", clean_login),
                "id": profile.get("id"),
                "avatar_url": profile.get("avatar_url", ""),
                "html_url": profile.get("html_url", f"https://github.com/{clean_login}"),
                "bio": profile.get("bio") or "",
                "public_repos": profile.get("public_repos", 0),
                "followers": profile.get("followers", 0),
            },
            "in_april_2024_train": hist_idx is not None,
            "historical_user_idx": hist_idx,
            "total_collected_repos": len(collected),
            "matched_count": len(matched),
            "matched_repos": matched,
            "unmatched_sample": unmatched_sample,
            "seed_weights": seed_weights,
            "rate_limit": rate_info,
        }
        self._github_cache[cache_key] = (time.monotonic(), payload)
        return payload

    def search_repos(self, q: str, limit: int = 20) -> list[dict[str, Any]]:
        query = (q or "").strip().lower()
        out = []
        # Fast path: scan top 80k active repos first; only scan full 985k catalog if fewer than `limit` hits.
        fast_window = self.repo_search_order[:80000]
        for idx in fast_window:
            idx = int(idx)
            if not query or query in self.repo_name_lower[idx]:
                out.append(
                    {
                        "id": int(self.items[idx]),
                        "name": self.repo_name_list[idx],
                        "train_users": int(self.item_deg[idx]),
                        "pr_users": int(self.pop_pr[idx]),
                        "is_head": bool(self.head_mask[idx]),
                    }
                )
                if len(out) >= limit:
                    return out
        if query:
            for idx in self.repo_search_order[80000:]:
                idx = int(idx)
                if query in self.repo_name_lower[idx]:
                    out.append(
                        {
                            "id": int(self.items[idx]),
                            "name": self.repo_name_list[idx],
                            "train_users": int(self.item_deg[idx]),
                            "pr_users": int(self.pop_pr[idx]),
                            "is_head": bool(self.head_mask[idx]),
                        }
                    )
                    if len(out) >= limit:
                        break
        return out

    def search_users(self, q: str, limit: int = 24) -> list[dict[str, Any]]:
        query = (q or "").strip().lower()
        out = []
        if not query:
            return self.random_users(limit)
        exact = self.user_name_to_idx.get(query)
        if exact is not None:
            out.append(self._user_chip(exact))
        elif query.isdigit():
            pos = int(np.searchsorted(self.users, int(query)))
            if pos < len(self.users) and int(self.users[pos]) == int(query):
                out.append(self._user_chip(pos))
        if len(out) < limit:
            seen = {row["id"] for row in out}
            for idx, name in enumerate(self.user_name_lower):
                if query in name and int(self.users[idx]) not in seen:
                    out.append(self._user_chip(idx))
                    if len(out) >= limit:
                        break
        return out

    def random_users(self, limit: int = 12) -> list[dict[str, Any]]:
        rng = np.random.default_rng()
        pick = rng.choice(
            self.rich_user_indices,
            size=min(limit, len(self.rich_user_indices)),
            replace=False,
        )
        return [self._user_chip(int(idx)) for idx in pick]

    def _user_chip(self, idx: int) -> dict[str, Any]:
        return {
            "idx": idx,
            "id": int(self.users[idx]),
            "name": self.user_name_list[idx],
            "degree": int(self.user_deg[idx]),
            "pr_count": int(self.user_pr_counts[idx]),
        }

    def telemetry_experiments(self) -> dict[str, Any]:
        exp_dir = PROJECT / "docs" / "experiments"
        new_summary = load_json(exp_dir / "2024-04-pr-ngcf-freedom-dropout" / "summary.json")
        repro_random = load_json(exp_dir / "2024-04-pr-reproduction" / "random.json")
        repro_temporal = load_json(exp_dir / "2024-04-pr-reproduction" / "temporal.json")

        curve_specs = [
            ("MF-BPR", "mf_none_g1.0_s42_d64_none", "arch", ("epochs.json", "replay_epochs.json")),
            ("NGCF (lr=0.001)", "ngcf_none_g1.0_s42_d64_none", "arch", ("epochs.json", "replay_epochs.json")),
            ("LightGCN 原版", "lightgcn_none_g1.0_s42_d64_none", "base", ("epochs.json", "replay_epochs.json")),
            ("Random DropEdge (0.8)", "lightgcn_none_g1.0_s42_d64_random", "pruning", ("epochs.json", "replay_epochs.json")),
            ("FREEDOM Protect-PR (0.8)", "lightgcn_none_g1.0_s42_d64_protect-pr", "pruning", ("epochs.json", "replay_epochs.json")),
            ("FREEDOM (0.8)", "lightgcn_none_g1.0_s42_d64_uniform-rate", "freedom", ("epochs.json", "replay_epochs.json")),
            ("FREEDOM (0.7)", "lightgcn_none_g1.0_s42_d64_uniform-rate_kr0.7", "freedom", ("epochs.json", "replay_epochs.json")),
            ("FREEDOM (0.6)", "lightgcn_none_g1.0_s42_d64_uniform-rate_kr0.6", "freedom", ("epochs.json", "replay_epochs.json")),
            ("FREEDOM (0.5)", "lightgcn_none_g1.0_s42_d64_uniform-rate_kr0.5", "freedom", ("epochs.json", "replay_epochs.json")),
        ]

        def load_curves(ds_name: str):
            out = []
            runs_root = self.data_root / "datasets" / ds_name / "runs"
            if not runs_root.is_dir():
                return out
            for label, run_name, group, candidates in curve_specs:
                run_dir = runs_root / run_name
                if not run_dir.is_dir():
                    continue
                for fname in candidates:
                    p = run_dir / fname
                    if p.is_file():
                        ep_data = load_json(p).get("epochs", [])
                        if ep_data:
                            test_path = run_dir / "test.json"
                            test_metrics = load_json(test_path) if test_path.is_file() else {}
                            out.append(
                                {
                                    "label": label,
                                    "run": run_name,
                                    "group": group,
                                    "source": "replay" if fname == "replay_epochs.json" else "training",
                                    "test": {
                                        "recall@10": test_metrics.get("recall@10"),
                                        "ndcg@10": test_metrics.get("ndcg@10"),
                                        "recall@20": test_metrics.get("recall@20"),
                                        "ndcg@20": test_metrics.get("ndcg@20"),
                                        "tail_recall@20": test_metrics.get("tail_recall@20"),
                                        "head_exposure@20": test_metrics.get("head_exposure@20"),
                                        "coverage@20": test_metrics.get("coverage@20"),
                                    }
                                    if test_metrics
                                    else None,
                                    "epochs": [
                                        {
                                            "epoch": e["epoch"],
                                            "loss": e["loss"],
                                            "recall@10": e["recall@10"],
                                            "ndcg@10": e["ndcg@10"],
                                            "recall@20": e["recall@20"],
                                            "ndcg@20": e["ndcg@20"],
                                            "tail_recall@20": e["tail_recall@20"],
                                            "head_exposure@20": e["head_exposure@20"],
                                            "coverage@20": e["coverage@20"],
                                            "seconds": e.get("seconds"),
                                            "peak_cuda_mib": e.get("peak_cuda_mib"),
                                            "archive_text_ndcg@20": (
                                                e.get("content_subgroups", {})
                                                .get("archive_text", {})
                                                .get("ndcg@20")
                                            ),
                                        }
                                        for e in ep_data
                                    ],
                                }
                            )
                        break
            return out

        curves_random = load_curves("720h_random_pr_s42_u0")
        curves_temporal = load_curves("720h_temporal_pr_s42_u0")

        bundled_path = exp_dir / "2024-04-pr-ngcf-freedom-dropout" / "curves.json"
        if bundled_path.is_file():
            bundled = load_json(bundled_path)
            if not curves_random:
                curves_random = list(bundled.get("random", []))
            if not curves_temporal:
                curves_temporal = list(bundled.get("temporal", []))

        igd_dir = exp_dir / "2024-04-pr-igd-gcn"
        igd_summary_path = igd_dir / "summary.json"
        igd_curves_path = igd_dir / "curves.json"
        if igd_summary_path.is_file() and igd_curves_path.is_file():
            igd_summary = load_json(igd_summary_path)
            igd_curves = load_json(igd_curves_path)

            def append_igd(target_list: list, split_key: str, run_id: str):
                if any(c.get("run") == "igd_gcn_final" for c in target_list):
                    return
                c_match = next(
                    (c for c in igd_curves.get(split_key, []) if c.get("run") == run_id), None
                )
                s_match = next(
                    (
                        m
                        for m in igd_summary.get(split_key, {}).get("models", [])
                        if m.get("run") == run_id
                    ),
                    None,
                )
                if not c_match:
                    return
                t = (s_match or {}).get("test", {})
                target_list.append(
                    {
                        "label": "IGD-GCN (本文模型)",
                        "run": "igd_gcn_final",
                        "group": "igd",
                        "source": "training",
                        "test": {
                            "recall@10": t.get("recall@10"),
                            "ndcg@10": t.get("ndcg@10"),
                            "recall@20": t.get("recall@20"),
                            "ndcg@20": t.get("ndcg@20"),
                            "tail_recall@20": t.get("tail_recall@20"),
                            "head_exposure@20": t.get("head_exposure@20"),
                            "coverage@20": t.get("coverage@20"),
                        }
                        if t
                        else None,
                        "epochs": [
                            {
                                "epoch": e["epoch"],
                                "loss": e["loss"],
                                "recall@10": e["recall@10"],
                                "ndcg@10": e["ndcg@10"],
                                "recall@20": e["recall@20"],
                                "ndcg@20": e["ndcg@20"],
                                "tail_recall@20": e["tail_recall@20"],
                                "head_exposure@20": e["head_exposure@20"],
                                "coverage@20": e["coverage@20"],
                                "seconds": e.get("seconds"),
                                "peak_cuda_mib": e.get("peak_cuda_mib"),
                                "archive_text_ndcg@20": (
                                    e.get("content_subgroups", {})
                                    .get("archive_text", {})
                                    .get("ndcg@20")
                                ),
                            }
                            for e in c_match.get("epochs", [])
                        ],
                    }
                )

            append_igd(curves_random, "random", "W12_IGDGCN_L3_cmax025_reg1e4_CL005_hard05")
            append_igd(curves_temporal, "temporal", "IGDGCN_Final")

        return {
            "ngcf_freedom": new_summary,
            "igd_gcn": load_json(igd_summary_path) if igd_summary_path.is_file() else {},
            "reproduction": {"random": repro_random, "temporal": repro_temporal},
            "curves": curves_random,
            "curves_by_protocol": {"random": curves_random, "temporal": curves_temporal},
        }

    def telemetry_audit(self) -> dict[str, Any]:
        audits = {}
        for h in (24, 168, 336, 720):
            p = PROJECT / "docs" / "audits" / f"{h}h.json"
            if p.is_file():
                audits[f"{h}h"] = load_json(p)
        benchmarks = {}
        for name in ("pilot_benchmark", "matched_format_benchmark"):
            p = PROJECT / "docs" / "benchmarks" / f"{name}.json"
            if p.is_file():
                benchmarks[name] = load_json(p)
        env_path = PROJECT / "docs" / "environment.json"
        env = load_json(env_path) if env_path.is_file() else {}
        hours_dir = PROJECT / "state" / "hours"
        raw_total = (
            sum(load_json(p).get("raw_rows", 0) for p in hours_dir.glob("*.json"))
            if hours_dir.is_dir()
            else 159137833
        )
        return {
            "raw_events_total": raw_total or 159137833,
            "audits": audits,
            "benchmarks": benchmarks,
            "environment": env,
        }


def build_app(dataset: str = DATASET) -> FastAPI:
    engine = StudioEngine(dataset)
    app = FastAPI(title="大规模 GitHub 行为日志的开源项目推荐系统 · 综合展示平台")

    @app.get("/")
    def index():
        return FileResponse(PROJECT / "ui" / "studio.html")

    @app.get("/api/overview")
    def overview():
        presets = []
        for preset in PRESET_PROFILES:
            resolved = [r for r in preset["repos"] if engine.resolve_repo(full_name=r) is not None]
            if resolved:
                presets.append({**preset, "repos": resolved})
        return {
            "project_title": "大规模 GitHub 行为日志的开源项目推荐系统",
            "dataset": engine.dataset,
            "hours": engine.hours,
            "users": len(engine.users),
            "items": len(engine.items),
            "train_edges": int(len(engine.u)),
            "train_pr_edges": int((engine.b[:, 3] > 0).sum()),
            "boot_seconds": engine.boot_seconds,
            "default_model": engine.default_model,
            "models": [
                {"key": m["key"], "label": m["label"], "desc": m["desc"], "exact_foldin": True}
                for m in engine.model_catalog.values()
            ],
            "presets": presets,
        }

    @app.get("/api/github/recommend")
    def github_recommend(
        username: str = Query(..., min_length=1),
        model: str = Query("igd_gcn"),
        compare_base: bool = Query(True),
        use_historical_if_present: bool = Query(False),
        tail_boost: bool = Query(False),
        top_k: int = Query(12, ge=5, le=25),
        x_github_token: str | None = Header(default=None),
    ):
        try:
            acct = engine.fetch_github_account(username, token=x_github_token)
        except ValueError as e:
            raise HTTPException(400, str(e))
        except LookupError as e:
            raise HTTPException(404, str(e))
        except PermissionError as e:
            raise HTTPException(429, str(e))
        except Exception as e:
            raise HTTPException(502, f"连接 GitHub API 异常：{e}")

        model_key = model if model in engine.model_catalog else engine.default_model
        hist_idx = acct["historical_user_idx"]
        strategy = "foldin"
        primary = None
        baseline = None

        if use_historical_if_present and hist_idx is not None:
            strategy = "historical"
            primary = engine.historical_recommend(hist_idx, model_key, top_k=top_k, tail_boost=tail_boost)
            if compare_base and "lightgcn_base" in engine.model_catalog and model_key != "lightgcn_base":
                baseline = engine.historical_recommend(hist_idx, "lightgcn_base", top_k=top_k, tail_boost=tail_boost)
        elif acct["seed_weights"]:
            primary = engine.foldin_recommend(acct["seed_weights"], model_key, tail_boost=tail_boost, top_k=top_k)
            if compare_base and "lightgcn_base" in engine.model_catalog and model_key != "lightgcn_base":
                baseline = engine.foldin_recommend(
                    acct["seed_weights"], "lightgcn_base", tail_boost=tail_boost, top_k=top_k
                )
        elif hist_idx is not None:
            strategy = "historical"
            primary = engine.historical_recommend(hist_idx, model_key, top_k=top_k, tail_boost=tail_boost)

        return {
            "profile": acct["profile"],
            "in_april_2024_train": acct["in_april_2024_train"],
            "historical_profile": engine.historical_profile(hist_idx) if hist_idx is not None else None,
            "total_collected_repos": acct["total_collected_repos"],
            "matched_count": acct["matched_count"],
            "matched_repos": acct["matched_repos"][:40],
            "unmatched_sample": acct["unmatched_sample"],
            "rate_limit": acct["rate_limit"],
            "strategy": strategy,
            "primary": primary,
            "baseline": baseline,
        }

    @app.post("/api/foldin/custom")
    def custom_foldin(req: CustomFoldinRequest):
        seed_weights: dict[int, float] = {}
        matched = []
        missing = []
        for raw in req.repos:
            item = raw.strip()
            if not item:
                continue
            rid = int(item) if item.isdigit() else None
            idx = engine.resolve_repo(repo_id=rid, full_name=None if rid is not None else item)
            if idx is not None:
                seed_weights[idx] = 2.0
                matched.append(
                    {
                        "repo_id": int(engine.items[idx]),
                        "name": engine.repo_name_list[idx],
                        "train_users": int(engine.item_deg[idx]),
                        "pr_users": int(engine.pop_pr[idx]),
                    }
                )
            else:
                missing.append(item)
        if not seed_weights:
            raise HTTPException(400, "所选仓库均不在 2024 年 4 月候选池中，请从搜索列表重新选择。")
        model_key = req.model if req.model in engine.model_catalog else engine.default_model
        primary = engine.foldin_recommend(seed_weights, model_key, tail_boost=req.tail_boost, top_k=req.top_k)
        baseline = (
            engine.foldin_recommend(seed_weights, "lightgcn_base", tail_boost=req.tail_boost, top_k=req.top_k)
            if "lightgcn_base" in engine.model_catalog and model_key != "lightgcn_base"
            else None
        )
        return {"matched": matched, "missing": missing, "primary": primary, "baseline": baseline}

    @app.get("/api/repos/search")
    def repos_search(q: str = "", limit: int = Query(20, ge=1, le=50)):
        return {"results": engine.search_repos(q, limit)}

    @app.get("/api/users/search")
    def users_search(q: str = "", limit: int = Query(24, ge=1, le=60)):
        return {"results": engine.search_users(q, limit)}

    @app.get("/api/users/random")
    def users_random(limit: int = Query(12, ge=1, le=30)):
        return {"results": engine.random_users(limit)}

    @app.get("/api/historical/compare")
    def historical_compare(uid: int = Query(...), top_k: int = Query(10, ge=5, le=20)):
        pos = int(np.searchsorted(engine.users, uid))
        if pos >= len(engine.users) or int(engine.users[pos]) != uid:
            raise HTTPException(404, f"未找到历史开发者 ID: {uid}")
        profile = engine.historical_profile(pos)
        champion_key = engine.default_model
        champion = engine.historical_recommend(pos, champion_key, top_k=top_k)
        base = (
            engine.historical_recommend(pos, "lightgcn_base", top_k=top_k)
            if "lightgcn_base" in engine.model_catalog
            else None
        )
        popular = engine.historical_recommend(pos, "popular", top_k=top_k)
        overlap = None
        if base:
            s1 = {r["id"] for r in champion["results"]}
            s2 = {r["id"] for r in base["results"]}
            overlap = len(s1 & s2)
        return {
            "profile": profile,
            "champion": champion,
            "baseline": base,
            "popular": popular,
            "overlap_with_base": overlap,
        }

    @app.get("/api/telemetry/experiments")
    def telemetry_experiments():
        return engine.telemetry_experiments()

    @app.get("/api/telemetry/audit")
    def telemetry_audit():
        return engine.telemetry_audit()

    return app


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="大规模 GitHub 行为日志的开源项目推荐系统 · 综合展示平台")
    p.add_argument("--dataset", default=DATASET)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8788)
    p.add_argument("--open", action="store_true", help="Open browser automatically once server is ready")
    args = p.parse_args()
    import socket
    import threading
    import webbrowser
    import uvicorn

    url = f"http://{args.host}:{args.port}"
    print(f"[GitHubRec Studio] Loading dataset & model weights...", flush=True)
    app = build_app(args.dataset)
    print(f"[GitHubRec Studio] Ready at {url}", flush=True)
    if args.open:
        def _open_when_ready():
            for _ in range(60):
                try:
                    with socket.create_connection((args.host, args.port), timeout=0.5):
                        webbrowser.open(url)
                        return
                except OSError:
                    time.sleep(0.25)

        threading.Thread(target=_open_when_ready, daemon=True).start()
    uvicorn.run(app, host=args.host, port=args.port)
