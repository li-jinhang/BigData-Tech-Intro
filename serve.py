"""Local course demonstration using only training edges and a selected checkpoint."""

import argparse
import sys
from pathlib import Path
from storage import DATA, PROJECT, load_json

sys.path.insert(0, str(DATA / "web_runtime"))
sys.path.insert(0, str(DATA / "runtime"))
from recommendation import RecommendationIndex
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse


def app_for(dataset, run):
    index = RecommendationIndex(dataset, run)
    app = FastAPI(title="开源项目推荐")

    @app.get("/")
    def page():
        return FileResponse(PROJECT / "demo.html")

    @app.get("/api/users")
    def options():
        return {
            "dataset": dataset,
            "hours": index.hours,
            "run": run,
            "items": len(index.items),
            "users": [
                {"id": int(key), "name": index.names.get(int(key)) or str(key)} for key in index.users
            ],
        }

    @app.get("/api/users/{uid}")
    def recommend(uid: int, mode: str = "personal"):
        try:
            return index.recommend(uid, mode)
        except KeyError:
            raise HTTPException(404, "Unknown historical developer")
        except ValueError:
            raise HTTPException(400, "Unknown ranking mode")

    return app


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dataset")
    p.add_argument("run")
    p.add_argument("--port", type=int, default=8765)
    a = p.parse_args()
    import uvicorn

    uvicorn.run(app_for(a.dataset, a.run), host="127.0.0.1", port=a.port)
