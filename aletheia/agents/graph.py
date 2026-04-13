"""GraphAgent — builds an author interaction graph and detects communities.

Maps to the Social Network Analysis seminar: nodes = anonymised authors,
edges = reply relationships derived from parent_id.

Swap-in point: extend _build_graph() to add edge weights (e.g. comment score)
or add bipartite projections without changing the agent interface.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List

import networkx as nx

from .base import BaseAgent


def _strip_prefix(parent_id: str) -> str:
    """Remove Reddit t1_/t3_ prefix from parent_id."""
    return re.sub(r"^t\d_", "", str(parent_id)) if parent_id else ""


class GraphAgent(BaseAgent):
    name: str = "graph"

    def run(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        posts: List[Dict] = input_data.get("posts", [])

        G = self._build_graph(posts)
        communities = self._detect_communities(G)
        stats = {
            "nodes": G.number_of_nodes(),
            "edges": G.number_of_edges(),
            "num_communities": len(set(communities.values())) if communities else 0,
        }

        print(
            f"[GraphAgent] Graph: {stats['nodes']} nodes, "
            f"{stats['edges']} edges, "
            f"{stats['num_communities']} communities"
        )
        return {**input_data, "graph": G, "communities": communities, "stats": stats}

    # ── Graph construction ────────────────────────────────────────────────────

    def _build_graph(self, posts: List[Dict]) -> nx.Graph:
        G = nx.Graph()

        # Index posts by id for parent lookup
        id_to_author: Dict[str, str] = {
            str(p["id"]): str(p.get("author", "unknown")) for p in posts
        }

        for post in posts:
            author = str(post.get("author", "unknown"))
            post_id = str(post.get("id", ""))
            parent_raw = str(post.get("parent_id", ""))
            parent_id = _strip_prefix(parent_raw)

            G.add_node(author)

            if parent_id and parent_id in id_to_author:
                parent_author = id_to_author[parent_id]
                if parent_author != author:  # skip self-loops
                    G.add_edge(author, parent_author)

        return G

    # ── Community detection ───────────────────────────────────────────────────

    def _detect_communities(self, G: nx.Graph) -> Dict[str, int]:
        if G.number_of_nodes() < 2:
            return {n: 0 for n in G.nodes()}

        try:
            import community as community_louvain  # python-louvain
            return community_louvain.best_partition(G)
        except ImportError:
            print("[GraphAgent] python-louvain not installed; falling back to connected components.")
            partition: Dict[str, int] = {}
            for idx, component in enumerate(nx.connected_components(G)):
                for node in component:
                    partition[node] = idx
            return partition
        except Exception as exc:
            print(f"[GraphAgent] Community detection failed ({exc}); assigning all to community 0.")
            return {n: 0 for n in G.nodes()}
