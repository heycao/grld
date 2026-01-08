import numpy as np

class CallGraph:
    """
    Represents a single Microservice Application (DAG).
    Strict Paper Implementation: Load (lambda) is directly equal to Users (U).
    """
    def __init__(
        self, 
        id: int,
        flow_matrix: np.ndarray, 
        qos_limit_ms: float,
        data_size_kb: float,
        users_u: int
    ):
        self.id = id
        self.flow_matrix = flow_matrix 
        self.num_total_services = flow_matrix.shape[0]
        
        # Constraints
        self.qos_limit_ms = qos_limit_ms
        self.data_size_kb = data_size_kb
        self.users_u = users_u
        
        # --- STRICT PAPER LOGIC ---
        # Table III lists 'Number of Users' but not 'Arrival Rate'.
        # We assume 1 User generates 1 Request/second.
        self.lam = float(users_u) 

        # --- Active Nodes & Topological Sort ---
        # 1. Identify services involved in this specific graph
        # A node is active if it has outgoing or incoming edges, 
        # OR if it's the only node in the graph (special case for single-node graphs).
        active_mask = (self.flow_matrix.sum(axis=1) > 0) | (self.flow_matrix.sum(axis=0) > 0)
        self.active_nodes = np.where(active_mask)[0].tolist()
        
        # fallback for single-node identity graphs [0]
        if not self.active_nodes and self.num_total_services == 1:
            self.active_nodes = [0]
            
        # 2. Determine execution order
        self.execution_order = self._get_topological_sort()

    def _get_topological_sort(self):
        if not self.active_nodes: return []
        
        # Initialize graph structure
        in_degree = {node: 0 for node in self.active_nodes}
        graph = {node: [] for node in self.active_nodes}
        
        # Build graph from matrix
        for u in self.active_nodes:
            # Check outgoing edges from u
            children = np.where(self.flow_matrix[u] > 0)[0]
            for v in children:
                if v in in_degree: 
                    graph[u].append(v)
                    in_degree[v] += 1
        
        # Kahn's Algorithm
        queue = [node for node in self.active_nodes if in_degree[node] == 0]
        sorted_list = []
        
        while queue:
            u = queue.pop(0)
            sorted_list.append(u)
            for v in graph[u]:
                in_degree[v] -= 1
                if in_degree[v] == 0: queue.append(v)
        
        # Fallback for cycles
        if len(sorted_list) < len(self.active_nodes):
            return sorted(self.active_nodes)
            
        return sorted_list
