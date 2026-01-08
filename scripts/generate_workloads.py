import random
import numpy as np
import networkx as nx
import itertools
import argparse
import pickle
import os
from collections import Counter
from tqdm import tqdm

from grld.envs.cluster import Cluster
from grld.envs.qos_model import QoSModel
from grld.envs.call_graph import CallGraph

class WorkloadGenerator:
    def __init__(self, num_servers=9, max_containers=3):
        self.num_servers = num_servers
        self.max_containers = max_containers
        self.qos_model = QoSModel()
        
        # STORAGE FOR FIXED DAGs (The "4 Applications")
        self.topology_library = {}
        self.conflict_library = {} # { (num_svc, threshold): static_matrix }

    def set_seed(self, seed):
        """Sets random seed for reproducibility."""
        random.seed(seed)
        np.random.seed(seed)

    def generate_dag(self, num_total_services, target_size):
        """
        Generates a connected DAG with exactly 'target_size' active nodes.
        The nodes are chosen from the range [0, num_total_services).
        """
        G = nx.DiGraph()
        
        # Add all possible services as nodes (some will be isolated/inactive)
        G.add_nodes_from(range(num_total_services))
        
        # 1. Pick WHICH services are in this app (e.g., Services 2, 5, 8, 9)
        active_nodes = sorted(random.sample(range(num_total_services), k=target_size))
        
        # 2. Build a Layered Structure ONLY among these nodes
        # This guarantees the graph size is exactly 'target_size'
        G.add_nodes_from(active_nodes)
        
        layers = []
        # Randomly partition the active nodes into layers
        remaining = active_nodes[:]
        while remaining:
            # Width is random but constrained to ensure we use all nodes
            width = random.randint(1, max(1, len(remaining) // 2)) 
            if len(remaining) - width < 1: # Ensure last layer gets nodes
                width = len(remaining)
            
            layers.append(remaining[:width])
            remaining = remaining[width:]

        # 3. Connect Layers (Ensure connectivity)
        for i in range(len(layers) - 1):
            src_layer = layers[i]
            dst_layer = layers[i+1]
            
            # Forward connections
            for u in src_layer:
                # Guaranteed connection to next layer
                targets = random.sample(dst_layer, k=min(len(dst_layer), random.randint(1, 2)))
                for v in targets:
                    G.add_edge(u, v)
        
        # 4. Create the N x N Matrix
        # (The matrix is size num_total_services x num_total_services, 
        # but only the rows/cols for 'active_nodes' are non-zero)
        full_matrix = np.zeros((num_total_services, num_total_services))
        sub_matrix = nx.to_numpy_array(G, nodelist=range(num_total_services))
        
        return sub_matrix

    def precompute_topologies(self, service_counts, graph_sizes, thresholds, variants_per_count=4, test_users_u=2):
        """
        Generates fixed topologies AND fixed conflict matrices for multiple thresholds.
        Ensures coverage and solvability against the TOUGHEST threshold.
        """
        print(f"--- Pre-computing {variants_per_count} fixed topologies & static conflicts ---")
        base_hardest_qos = 1200
        hardest_data = 1600

        # 1. Precompute ALL Conflict Matrices
        for total_svc in service_counts:
            for threshold in thresholds:
                matrix = self.generate_conflict_matrix(total_svc, threshold)
                # LOG: Dimensions and Identity
                print(f"  [Static Conflict Matrix] Svcs: {total_svc}, Threshold: {threshold}, Shape: {matrix.shape}")
                self.conflict_library[(total_svc, threshold)] = matrix
        
        # 2. Precompute Topologies (validating against the MAX threshold)
        max_threshold = max(thresholds)
        
        for total_svc in service_counts:
            print(f"  > Generating DAGs for {total_svc} Svcs (Validating against Max Threshold {max_threshold})...")
            
            # Use the high-conflict matrix for validation safety
            validation_matrix = self.conflict_library[(total_svc, max_threshold)]
            
            valid_batch_found = False
            attempt = 0
            hardest_qos = base_hardest_qos
            max_possible_coverage = variants_per_count * max(graph_sizes)
            enforce_coverage = (max_possible_coverage >= total_svc)

            while not valid_batch_found:
                attempt += 1
                candidate_topologies = []
                
                # Generate Batch with Uniqueness Check
                retries = 0
                while len(candidate_topologies) < variants_per_count:
                    target_size = graph_sizes[len(candidate_topologies) % len(graph_sizes)]
                    actual_size = min(target_size, total_svc)
                    new_dag = self.generate_dag(total_svc, actual_size)
                    
                    if not any(np.array_equal(new_dag, x) for x in candidate_topologies):
                        candidate_topologies.append(new_dag)
                    else:
                        retries += 1
                        if retries > 20: candidate_topologies.append(new_dag)

                # Coverage Check
                covered_services = set()
                for dag in candidate_topologies:
                    active_indices = np.where(np.sum(dag, axis=1) + np.sum(dag, axis=0) > 0)[0]
                    covered_services.update(active_indices)
                
                if enforce_coverage and len(covered_services) < total_svc:
                    continue 

                # Validation
                test_cluster = Cluster(total_svc, self.num_servers, self.max_containers, validation_matrix)
                test_graphs = []
                for i, flow in enumerate(candidate_topologies):
                    assert flow.shape[0] == total_svc, f"Flow matrix shape {flow.shape} != total_svc {total_svc}"
                    cg = CallGraph(
                        id=i, 
                        flow_matrix=flow, 
                        qos_limit_ms=hardest_qos,
                        data_size_kb=hardest_data,
                        users_u=test_users_u 
                    )
                    test_graphs.append(cg)
                
                if self.check_solvability(test_cluster, test_graphs):
                    self.topology_library[total_svc] = candidate_topologies
                    valid_batch_found = True
                    print(f"    [v] Total Svcs {total_svc}: Valid batch found (Attempts: {attempt}, Coverage: {len(covered_services)}/{total_svc})")
                    print(f"    Service IDs Covered: {sorted(list(covered_services))}")
                    for i, dag in enumerate(candidate_topologies):
                        # Verify shape matching
                        active_indices = sorted(np.where(np.sum(dag, axis=1) + np.sum(dag, axis=0) > 0)[0])
                        print(f"    App {chr(65+i)} (Flow Matrix: {dag.shape}, Active Nodes: {len(active_indices)}): {active_indices}")
                else:
                    if attempt >= 200:
                        hardest_qos += 200
                        attempt = 0

        print("--- Libraries Built ---\n")

        print("--- Topology Library Built ---\n")

    def generate_conflict_matrix(self, num_nodes, threshold):
        matrix = np.zeros((num_nodes, num_nodes))
        for i in range(num_nodes):
            for j in range(i + 1, num_nodes):
                if random.random() < threshold:
                    phi = random.uniform(0.1, 0.5) 
                    matrix[i][j] = phi
                    matrix[j][i] = phi
        return matrix

    def check_solvability(self, cluster, call_graphs):
        sorted_graphs = sorted(call_graphs, key=lambda g: g.qos_limit_ms)
        cluster.reset()
        
        for graph in sorted_graphs:
            current_server_idx = 0
            for node_id in graph.execution_order:
                placed = False
                parents = np.where(graph.flow_matrix[:, node_id] > 0)[0]
                preferred_servers = set()
                for p in parents:
                    preferred_servers.update(cluster.get_replicas(p))
                for srv_id in preferred_servers:
                    if cluster.place_replica(node_id, srv_id):
                        placed = True
                        break
                if not placed:
                    for i in range(self.num_servers):
                        srv_id = (current_server_idx + i) % self.num_servers
                        if cluster.place_replica(node_id, srv_id):
                            current_server_idx = srv_id 
                            placed = True
                            break
                if not placed: return False 
        satisfied_count, _ = self.qos_model.evaluate(cluster, call_graphs)
        return (satisfied_count == len(call_graphs))

    def generate_workloads(
        self,
        qos_limits,
        service_counts,
        data_sizes,
        thresholds,
        samples_per_combo=5, 
        max_attempts_per_sample=1000,
        desc="Generating"
    ):
        
        dataset = []
        skipped_combinations = []
        combinations = list(itertools.product(qos_limits, service_counts, data_sizes, thresholds))
        
        print(f"{desc}: {len(combinations)} combos x {samples_per_combo} samples...")

        for limit, num_svc, data_kb, threshold in tqdm(combinations, desc=desc):
            valid_samples = 0
            attempts = 0
            
            # Retrieve Static Library for this (SvcCount, Threshold)
            static_conflict_matrix = self.conflict_library[(num_svc, threshold)]
            available_topologies = self.topology_library[num_svc]
            variants_per_count = len(available_topologies)
            
            while valid_samples < samples_per_combo:
                attempts += 1
                if attempts > (samples_per_combo * max_attempts_per_sample):
                    skipped_combinations.append((limit, num_svc, data_kb, density))
                    break
                
                cluster = Cluster(num_svc, self.num_servers, self.max_containers, static_conflict_matrix)
                
                current_graphs = []
                for i in range(variants_per_count):
                    flow = available_topologies[i % len(available_topologies)]
                    # ENSURE: Same size
                    assert flow.shape[0] == num_svc, f"Flow matrix shape {flow.shape} != num_svc {num_svc}"
                    assert static_conflict_matrix.shape[0] == num_svc, f"Conflict matrix shape {static_conflict_matrix.shape} != num_svc {num_svc}"
                    
                    cg = CallGraph(
                        id=i,
                        flow_matrix=flow, 
                        qos_limit_ms=limit,
                        data_size_kb=int(data_kb * random.uniform(0.9, 1.1)), 
                        users_u=random.randint(2, 6)
                    )
                    current_graphs.append(cg)
                
                if self.check_solvability(cluster, current_graphs):
                    dataset.append({
                        "qos_limit": limit,
                        "num_services": num_svc,
                        "base_data_size": data_kb,
                        "conflict_coef_threshold": threshold,
                        "conflict_matrix": static_conflict_matrix,
                        "graphs_data": current_graphs 
                    })
                    valid_samples += 1
        
        self.print_distribution_report(dataset, skipped_combinations, desc)
        return dataset

    def print_distribution_report(self, dataset, skipped_combinations, desc):
        print("\n" + "="*60)
        print(f"      {desc.upper()} SET DISTRIBUTION REPORT")
        print("="*60)
        total_valid = len(dataset)
        total_skipped = len(skipped_combinations)
        
        print(f"Total Scenarios Generated: {total_valid}")
        print(f"Total Scenarios Skipped:   {total_skipped}")
        
        if total_valid == 0:
            print("="*60 + "\n")
            return

        # Distributions
        qos_dist = Counter([d['qos_limit'] for d in dataset])
        svc_dist = Counter([d['num_services'] for d in dataset])
        data_dist = Counter([d['base_data_size'] for d in dataset])
        
        # Collect actual active node counts from all graphs
        graph_complexity_dist = Counter()
        for d in dataset:
            for cg in d['graphs_data']:
                active_count = np.count_nonzero(np.sum(cg.flow_matrix, axis=1) + np.sum(cg.flow_matrix, axis=0))
                graph_complexity_dist[active_count] += 1
        
        print("\n--- QoS Limit Distribution (ms) ---")
        for qos in sorted(qos_dist.keys()):
            count = qos_dist[qos]
            print(f"  {qos:>4}ms: {count:>4} scenarios ({ (count/total_valid)*100:>5.1f}%)")
            
        print("\n--- Service Count Distribution (System Capacity) ---")
        for svc in sorted(svc_dist.keys()):
            count = svc_dist[svc]
            print(f"  {svc:>4} svcs: {count:>4} scenarios ({ (count/total_valid)*100:>5.1f}%)")

        print("\n--- App Complexity Distribution (Active Nodes) ---")
        total_graphs = total_valid * len(dataset[0]['graphs_data']) if dataset else 0
        for size in sorted(graph_complexity_dist.keys()):
            count = graph_complexity_dist[size]
            print(f"  Size {size:>2}: {count:>4} apps      ({ (count/total_graphs)*100:>5.1f}%)")
            
        print("\n--- Base Data Size Distribution (kb) ---")
        for size in sorted(data_dist.keys()):
            count = data_dist[size]
            print(f"  {size:>4}kb: {count:>4} scenarios ({ (count/total_valid)*100:>5.1f}%)")

        print("\n--- Conflict Threshold Distribution ---")
        dens_dist = Counter([d['conflict_coef_threshold'] for d in dataset])
        for dens in sorted(dens_dist.keys()):
            count = dens_dist[dens]
            print(f"  {dens:>4}: {count:>4} scenarios ({ (count/total_valid)*100:>5.1f}%)")
            
        print("="*60 + "\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate split training/testing workloads.")
    
    # Env Params
    parser.add_argument("--num_servers", type=int, default=9)
    parser.add_argument("--max_containers", type=int, default=3)
    parser.add_argument("--conflict_thresholds", type=float, nargs="+", default=[0.2, 0.3 ,0.4, 0.5 ,0.6], help="Grid of conflict densities")
    
    # Grid Params
    parser.add_argument("--qos_limits", type=int, nargs="+", default=[1200, 1400, 1600, 1800, 2000])
    parser.add_argument("--service_counts", type=int, nargs="+", default=[4, 6, 8, 10])
    parser.add_argument("--graph_sizes", type=int, nargs="+", default=[4, 6, 8], help="Application complexity (number of active nodes)")
    parser.add_argument("--data_sizes", type=int, nargs="+", default=[400, 800, 1200, 1600])
    
    # Split Settings
    parser.add_argument("--variants_per_count", type=int, default=4)
    parser.add_argument("--train_samples", type=int, default=4, help="Samples per combo for TRAIN set")
    parser.add_argument("--test_samples", type=int, default=1, help="Samples per combo for TEST set")
    parser.add_argument("--test_users_u", type=int, default=2, help="User count for solvability test")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--output_dir", type=str, default="data/")

    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    # 1. Initialize Generator
    gen = WorkloadGenerator(
        num_servers=args.num_servers, 
        max_containers=args.max_containers
    )
    gen.set_seed(args.seed)
    
    # 2. Build Shared Topology Library (The "Apps")
    gen.precompute_topologies(args.service_counts, args.graph_sizes, args.conflict_thresholds, args.variants_per_count, test_users_u=args.test_users_u)
    
    # 3. Generate TRAIN Set
    print("\n>>> Generating TRAINING Data...")
    train_dataset = gen.generate_workloads(
        qos_limits=args.qos_limits,
        service_counts=args.service_counts,
        data_sizes=args.data_sizes,
        thresholds=args.conflict_thresholds,
        samples_per_combo=args.train_samples,
        desc="Train"
    )
    
    # 4. Generate TEST Set (Uses same gen instance -> same topologies)
    print("\n>>> Generating TESTING Data...")
    test_dataset = gen.generate_workloads(
        qos_limits=args.qos_limits,
        service_counts=args.service_counts,
        data_sizes=args.data_sizes,
        thresholds=args.conflict_thresholds,
        samples_per_combo=args.test_samples,
        desc="Test"
    )
    
    # 5. Save Splits
    train_path = os.path.join(args.output_dir, "workloads_train.pkl")
    test_path = os.path.join(args.output_dir, "workloads_test.pkl")
    
    with open(train_path, "wb") as f:
        pickle.dump(train_dataset, f)
    with open(test_path, "wb") as f:
        pickle.dump(test_dataset, f)
        
    print(f"\n[DONE]")
    print(f"Train Set: {len(train_dataset)} scenarios -> {train_path}")
    print(f"Test Set:  {len(test_dataset)} scenarios -> {test_path}")
