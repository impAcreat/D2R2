"""Build reversed-PageRank and SCC-DAG GRN order controls."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import networkx as nx
import pandas as pd
import torch


def complete_order(ranked: list[int], all_indices: list[int]) -> list[int]:
    seen = set(ranked)
    return ranked + [idx for idx in all_indices if idx not in seen]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pagerank-csv", required=True)
    parser.add_argument("--grn-csv", required=True)
    parser.add_argument("--index-csv", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    pagerank = pd.read_csv(args.pagerank_csv).sort_values("Rank")
    grn = pd.read_csv(args.grn_csv)
    index = pd.read_csv(args.index_csv)

    gene_to_index = dict(zip(index["gene"].astype(str), index["index"].astype(int)))
    all_indices = sorted(gene_to_index.values())
    rank_by_gene = {
        gene: rank
        for rank, gene in zip(
            pagerank["Rank"].astype(int), pagerank["Gene"].astype(str)
        )
        if gene in gene_to_index
    }
    pagerank_genes = list(rank_by_gene)

    reverse_ranked = [gene_to_index[gene] for gene in reversed(pagerank_genes)]
    reverse_order = complete_order(reverse_ranked, all_indices)

    graph = nx.DiGraph()
    for row in grn.itertuples(index=False):
        source = str(row.TF)
        target = str(row.target)
        if source not in gene_to_index or target not in gene_to_index:
            continue
        weight = float(row.importance)
        if graph.has_edge(source, target):
            graph[source][target]["weight"] += weight
        else:
            graph.add_edge(source, target, weight=weight)

    connected_genes = sorted(
        (gene for gene in graph.nodes if graph.degree(gene) > 0),
        key=lambda gene: gene_to_index[gene],
    )
    connected = graph.subgraph(connected_genes).copy()
    condensation = nx.condensation(connected)

    fallback_rank = len(gene_to_index) + 1

    def component_key(component_id: int) -> tuple[float, int, int]:
        members = condensation.nodes[component_id]["members"]
        outgoing_weight = sum(
            float(data.get("weight", 1.0))
            for gene in members
            for _, _, data in connected.out_edges(gene, data=True)
        )
        best_rank = min(rank_by_gene.get(gene, fallback_rank) for gene in members)
        first_index = min(gene_to_index[gene] for gene in members)
        return (-outgoing_weight, best_rank, first_index)

    component_order = list(
        nx.lexicographical_topological_sort(condensation, key=component_key)
    )
    topology_genes: list[str] = []
    for component_id in component_order:
        members = condensation.nodes[component_id]["members"]
        topology_genes.extend(
            sorted(
                members,
                key=lambda gene: (
                    rank_by_gene.get(gene, fallback_rank),
                    gene_to_index[gene],
                ),
            )
        )

    topology_ranked = [gene_to_index[gene] for gene in topology_genes]
    remaining_by_pagerank = [
        gene_to_index[gene]
        for gene in pagerank_genes
        if gene not in set(topology_genes)
    ]
    topology_order = complete_order(
        topology_ranked + remaining_by_pagerank, all_indices
    )

    expected = list(range(len(all_indices)))
    for name, order in {
        "reverse_pagerank": reverse_order,
        "grn_topology_scc": topology_order,
    }.items():
        if sorted(order) != expected:
            raise ValueError(f"{name} is not a complete gene permutation")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        torch.tensor(reverse_order, dtype=torch.long),
        output_dir / "reverse_pagerank_order.pt",
    )
    torch.save(
        torch.tensor(topology_order, dtype=torch.long),
        output_dir / "grn_topology_scc_order.pt",
    )

    metadata = {
        "genes": len(all_indices),
        "pagerank_covered": len(pagerank_genes),
        "grn_edges": connected.number_of_edges(),
        "grn_connected_genes": connected.number_of_nodes(),
        "scc_count": condensation.number_of_nodes(),
        "cyclic_scc_count": sum(
            len(condensation.nodes[node]["members"]) > 1
            for node in condensation.nodes
        ),
        "reverse_pagerank_first10_genes": [
            index.set_index("index").loc[idx, "gene"] for idx in reverse_order[:10]
        ],
        "grn_topology_scc_first10_genes": [
            index.set_index("index").loc[idx, "gene"] for idx in topology_order[:10]
        ],
    }
    (output_dir / "grn_order_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
