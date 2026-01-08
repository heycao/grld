import math
import numpy as np

class QoSModel:
    """
    The 'Math Engine' for the paper.
    Aggregates latencies from Cluster and checks QoS Satisfaction (Eq 11).
    """
    def __init__(self):
        pass # Physics constants moved to Cluster

    # Note: 'conflict_matrix' removed from arguments
    def evaluate(self, cluster, call_graphs: list):
        
        # 1. Build Server Map (Required to know who neighbors are)
        # We can optimize this by maintaining it inside Cluster if we wanted, 
        # but building it here is fine for now.
        server_map = {}
        for svc_id, server_list in cluster.lookup.items():
            for srv in server_list:
                if srv not in server_map: server_map[srv] = []
                server_map[srv].append(svc_id)

        count = 0
        details = {}
        
        for i, graph in enumerate(call_graphs):
            # Signature is now just (Cluster, Map, Graph)
            latency = self.calculate_graph_latency(cluster, server_map, graph)
            satisfied = (latency <= graph.qos_limit_ms)
            
            if satisfied: count += 1
            details[f"Graph_{i}"] = {"latency": latency, "satisfied": satisfied}
            
        return count, details

    def calculate_graph_latency(self, cluster, server_map, graph):
        
        # A. Uplink
        t_up = cluster.get_uplink_latency(graph.data_size_kb, graph.users_u)

        # B. Processing (Now utilizing Cluster's conflict logic)
        node_latencies = {}
        for u_id in graph.execution_order:
            replicas = cluster.get_replicas(u_id)
            if not replicas: return float('inf')
            
            base_time = cluster.get_processing_latency(graph.lam, len(replicas))
            
            avg_latency = 0
            for srv in replicas:
                neighbors = server_map.get(srv, [])
                
                # CLEAN CALL: Ask Cluster for the penalty
                multiplier = cluster.get_conflict_multiplier(u_id, neighbors)
                
                avg_latency += (base_time * multiplier)
            
            node_latencies[u_id] = avg_latency / len(replicas)

        # C. Routing (Rest of Critical Path Logic)
        completion_times = {}
        for u_id in graph.execution_order:
            max_arrival_time = 0
            
            # Find parents of u_id in the execution graph
            parents = np.where(graph.flow_matrix[:, u_id] > 0)[0]
            
            for p_id in parents:
                parent_finish_time = completion_times[p_id]
                
                # Calculate Avg Routing Path p -> u
                replicas_p = cluster.get_replicas(p_id)
                replicas_u = cluster.get_replicas(u_id)
                
                t_route_pu = 0
                if replicas_p and replicas_u:
                    total_hops = 0
                    pairs = 0
                    for s_p in replicas_p:
                        for s_u in replicas_u:
                            extra = 1 if s_p != s_u else 0
                            total_hops += extra
                            pairs += 1
                    avg_hops = total_hops / max(1, pairs)
                    
                    t_route_pu = cluster.get_routing_latency(
                        data_size_kb=graph.data_size_kb,
                        hops=avg_hops
                    )
                
                arrival = parent_finish_time + t_route_pu
                if arrival > max_arrival_time:
                    max_arrival_time = arrival
            completion_times[u_id] = max_arrival_time + node_latencies[u_id]

        return t_up + max(completion_times.values(), default=0)
