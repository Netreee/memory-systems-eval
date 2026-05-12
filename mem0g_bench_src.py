#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""mem0g (graph-enhanced mem0) memory backend for AgeMem benchmarks.

mem0 + Neo4j graph: entity extraction → relationship triplets → conflict resolution.
核心特性: include_graph=True, 检索返回 vector hits + graph relations。

依赖: Neo4j server (Docker), Qdrant server (Docker), neo4j Python driver
论文: arXiv:2504.19413, Section 2.2

论文配置:
  - m=10 previous messages for context
  - s=10 similar memories for comparison
  - GPT-4o-mini (我们用 DashScope qwen-plus)
"""

import os
import sys
import time as _time
from pathlib import Path
from typing import Any, Dict, List, Optional

os.environ["MEM0_TELEMETRY"] = "false"

sys.path.insert(0, str(Path(__file__).parent))
from simpleMem_src import get_config, Evidence


def build_mem0g_config(collection_name: str) -> Dict[str, Any]:
    """Build mem0 config with graph store (Neo4j) enabled."""
    conf = get_config()

    neo4j_url = os.getenv("NEO4J_URL", "bolt://localhost:7687")
    neo4j_user = os.getenv("NEO4J_USER", "neo4j")
    neo4j_pass = os.getenv("NEO4J_PASSWORD", "password")

    return {
        "vector_store": {
            "provider": "qdrant",
            "config": {
                "collection_name": collection_name,
                "embedding_model_dims": conf.embedding.get("dim", 1024),
                "host": "localhost",
                "port": 6333,
            },
        },
        "embedder": {
            "provider": "openai",
            "config": {
                "model": conf.embedding.get("model"),
                "api_key": conf.embedding.get("api_key"),
                "openai_base_url": conf.embedding.get("base_url"),
                "embedding_dims": conf.embedding.get("dim", 1024),
            },
        },
        "llm": {
            "provider": "openai",
            "config": {
                "model": conf.llm.get("model"),
                "api_key": conf.llm.get("api_key"),
                "openai_base_url": conf.llm.get("base_url"),
                "max_tokens": 2000,
                "temperature": 0.1,
            },
        },
        "graph_store": {
            "provider": "neo4j",
            "config": {
                "url": neo4j_url,
                "username": neo4j_user,
                "password": neo4j_pass,
            },
            "llm": {
                "provider": "openai",
                "config": {
                    "model": conf.llm.get("model"),
                    "api_key": conf.llm.get("api_key"),
                    "openai_base_url": conf.llm.get("base_url"),
                    "max_tokens": 2000,
                    "temperature": 0.1,
                },
            },
        },
        "version": "v1.1",
    }


class Mem0GMemory:
    """mem0 with graph store — returns vector hits + graph relations."""

    def __init__(self, collection_name: str):
        from mem0 import Memory
        import httpx
        self._collection_name = collection_name
        config = build_mem0g_config(collection_name)
        self.memory = Memory.from_config(config)
        # 每个实例用唯一 user_id，避免并行 reset 时清掉其他进程的 Neo4j 数据
        self.user_id = f"bench_{collection_name}"
        self.chunks_added = 0
        self._ingest_time_ms = 0

        # Patch timeout: 默认 600s 太长，16 路并发时挂死。改为 60s + 3 次重试
        short_timeout = httpx.Timeout(connect=5.0, read=60.0, write=60.0, pool=60.0)
        self.memory.llm.client = self.memory.llm.client.copy(timeout=short_timeout)
        try:
            self.memory.graph.llm.client = self.memory.graph.llm.client.copy(timeout=short_timeout)
        except Exception:
            pass

    @property
    def mem_size(self) -> int:
        try:
            results = self.memory.get_all(user_id=self.user_id, limit=10000)
            items = results.get("results", []) if isinstance(results, dict) else results
            return len(items)
        except Exception:
            return self.chunks_added

    def add_memory(self, text: str, metadata: Optional[Dict] = None) -> None:
        import logging
        import signal

        # 硬超时：90s，SSL poll 阻塞时 httpx timeout 不生效，用 signal.alarm 兜底
        def _timeout_handler(signum, frame):
            raise TimeoutError("add_memory hard timeout (90s)")

        # Patch _add_to_graph 使其不抛异常——保证 vector 存储不被 graph 失败拖累
        original_add_to_graph = self.memory._add_to_graph
        def safe_add_to_graph(*args, **kwargs):
            try:
                return original_add_to_graph(*args, **kwargs)
            except Exception as e:
                logging.debug(f"mem0g graph add failed (vector unaffected): {type(e).__name__}: {str(e)[:80]}")
                return []

        self.memory._add_to_graph = safe_add_to_graph
        try:
            for attempt in range(3):
                old_handler = signal.signal(signal.SIGALRM, _timeout_handler)
                signal.alarm(90)
                try:
                    self.memory.add(
                        text,
                        user_id=self.user_id,
                        metadata=metadata or {},
                        infer=True,
                    )
                    signal.alarm(0)
                    break
                except TimeoutError as e:
                    signal.alarm(0)
                    logging.warning(f"mem0g add_memory timeout attempt {attempt+1}/3: {str(e)[:60]}")
                    if attempt == 2:
                        logging.warning(f"mem0g add_memory gave up after 3 timeout retries")
                except Exception as e:
                    signal.alarm(0)
                    logging.warning(f"mem0g add_memory failed: {type(e).__name__}: {str(e)[:100]}")
                    break
                finally:
                    signal.signal(signal.SIGALRM, old_handler)
        finally:
            self.memory._add_to_graph = original_add_to_graph

        self.chunks_added += 1

    def retrieve(self, query: str, top_k: int = 10) -> List[Evidence]:
        """Retrieve from both vector store and graph store."""
        try:
            results = self.memory.search(query, user_id=self.user_id, limit=top_k)
        except Exception as e:
            import logging
            logging.warning(f"mem0g retrieve failed: {type(e).__name__}: {str(e)[:100]}")
            return []

        evidences: List[Evidence] = []

        if not isinstance(results, dict):
            return evidences

        # Vector hits
        for hit in results.get("results", []):
            content = hit.get("memory", "")
            meta = {
                "source": "mem0g",
                "type": "vector",
                "score": hit.get("score", 0.0),
                "id": hit.get("id", ""),
            }
            if hit.get("metadata"):
                meta.update(hit["metadata"])
            evidences.append(Evidence(content=content, metadata=meta))

        # Graph relations
        for rel in results.get("relations", []):
            source = rel.get("source", "")
            relation = rel.get("relation") or rel.get("relationship", "")
            target = rel.get("target") or rel.get("destination", "")
            relation_text = f"{source} --[{relation}]--> {target}"
            meta = {"source": "mem0g", "type": "graph_relation"}
            meta.update(rel)
            evidences.append(Evidence(content=relation_text, metadata=meta))

        return evidences

    def reset(self) -> None:
        # 不调 self.memory.reset()——它会 MATCH (n) DETACH DELETE n 清空整个 Neo4j
        # 改为：只清本 user_id 的 Qdrant collection + Neo4j 节点
        import logging
        try:
            # 清 Qdrant（按 collection name 隔离，安全）
            self.memory.vector_store.delete_col()
        except Exception as e:
            logging.warning(f"mem0g reset vector failed: {e}")
        try:
            # 清 Neo4j 中属于本 user_id 的节点（graph 是 MemoryGraph，内部 .graph 是 Neo4jGraph）
            self.memory.graph.graph.query(
                "MATCH (n) WHERE n.user_id = $uid DETACH DELETE n",
                params={"uid": self.user_id},
            )
        except Exception as e:
            logging.warning(f"mem0g reset graph failed: {e}")
        self.chunks_added = 0
