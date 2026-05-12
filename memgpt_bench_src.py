# -*- coding: utf-8 -*-
"""MemGPT/Letta adapter for AgeMem BaseMemorySystem.

Ported from memoRaxis/gaoang/src/memgpt_memory.py (for MAB benchmarks) with these changes:
  - dashscope instead of ark_multimodal -> no embedding proxy needed
  - Letta 0.16.7 server-side /archival-memory/search (no client-side cosine hack)
  - embedding_dim 1024 (dashscope text-embedding-v3), chunk_size 1000 aligned with A-MEM baseline

Design: Letta is used as an isolated archival vector store per instance.
The agent's own chat loop / function chaining is NOT invoked — our R1/R2/R3 adaptors
drive retrieval, so MemGPT is apples-to-apples with other memory systems.
"""

import os
import time
from typing import Any, Dict, List, Optional

import requests

from simpleMem_src.memory_interface import BaseMemorySystem, Evidence

LETTA_BASE = os.getenv("LETTA_BASE_URL", "http://127.0.0.1:8283/v1").rstrip("/")
DASHSCOPE_BASE = "https://dashscope.aliyuncs.com/compatible-mode/v1"


class MemGPTMemory(BaseMemorySystem):
    def __init__(
        self,
        agent_name: str,
        base_url: Optional[str] = None,
        llm_model: str = "qwen-plus",
        embedding_model: str = "text-embedding-v3",
        embedding_dim: int = 1024,
        chunk_size: int = 1000,
        context_window: int = 32000,
        timeout: float = 120.0,
    ):
        self.agent_name = agent_name
        self.base_url = (base_url or LETTA_BASE).rstrip("/")
        self.llm_model = llm_model
        self.embedding_model = embedding_model
        self.embedding_dim = embedding_dim
        self.chunk_size = chunk_size
        self.context_window = context_window
        self.timeout = timeout

        self._wait_ready()
        self.agent_id = self._get_or_create_agent_id()

    def _wait_ready(self, max_wait_s: float = 30.0) -> None:
        deadline = time.time() + max_wait_s
        last_err = None
        while time.time() < deadline:
            try:
                r = requests.get(f"{self.base_url}/health/", timeout=5)
                if r.status_code == 200:
                    return
            except Exception as e:
                last_err = e
            time.sleep(0.5)
        raise RuntimeError(f"Letta server not ready at {self.base_url}: {last_err}")

    def _req(self, method: str, path: str, *, params=None, json=None) -> Any:
        url = f"{self.base_url}{path}"
        r = requests.request(method, url, params=params, json=json, timeout=self.timeout)
        if r.status_code >= 400:
            raise RuntimeError(f"Letta API {r.status_code} {method} {path}: {r.text[:500]}")
        return None if r.status_code == 204 else r.json()

    def _build_agent_payload(self) -> Dict[str, Any]:
        return {
            "name": self.agent_name,
            "llm_config": {
                "model": self.llm_model,
                "model_endpoint_type": "openai",
                "model_endpoint": DASHSCOPE_BASE,
                "context_window": self.context_window,
            },
            "embedding_config": {
                "embedding_model": self.embedding_model,
                "embedding_endpoint_type": "openai",
                "embedding_endpoint": DASHSCOPE_BASE,
                "embedding_dim": self.embedding_dim,
                "embedding_chunk_size": self.chunk_size,
            },
        }

    def _find_agent(self) -> Optional[Dict[str, Any]]:
        try:
            r = requests.get(
                f"{self.base_url}/agents/",
                params={"name": self.agent_name, "limit": 1},
                timeout=self.timeout,
            )
            if r.status_code == 200:
                lst = r.json()
                if isinstance(lst, list) and lst:
                    return lst[0]
                if isinstance(lst, dict) and lst.get("agents"):
                    return lst["agents"][0]
        except Exception:
            pass
        return None

    def _create_agent(self) -> Dict[str, Any]:
        return self._req("POST", "/agents/", json=self._build_agent_payload())

    def _get_or_create_agent_id(self) -> str:
        a = self._find_agent()
        if a:
            return a["id"]
        return self._create_agent()["id"]

    def reset(self) -> None:
        a = self._find_agent()
        if a:
            self._req("DELETE", f"/agents/{a['id']}")
        self.agent_id = self._create_agent()["id"]

    def add_memory(self, data: str, metadata: Optional[Dict[str, Any]] = None) -> None:
        tags: List[str] = []
        if metadata:
            for k in ("instance_idx", "chunk_id", "doc_id", "period", "episode_id"):
                if k in metadata:
                    tags.append(f"{k}_{metadata[k]}")
        payload: Dict[str, Any] = {"text": data}
        if tags:
            payload["tags"] = tags
        self._req("POST", f"/agents/{self.agent_id}/archival-memory", json=payload)

    def retrieve(self, query: str, top_k: int = 5) -> List[Evidence]:
        resp = self._req(
            "GET",
            f"/agents/{self.agent_id}/archival-memory/search",
            params={"query": query, "top_k": top_k},
        )
        results = resp.get("results", []) if isinstance(resp, dict) else (resp or [])
        out: List[Evidence] = []
        for rank, item in enumerate(results[:top_k]):
            content = item.get("content", item.get("text", ""))
            out.append(
                Evidence(
                    content=content,
                    metadata={
                        "source": "letta_archival",
                        "rank": rank,
                        "passage_id": item.get("id"),
                        "tags": item.get("tags", []),
                    },
                )
            )
        return out
