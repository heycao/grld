import math
import numpy as np

class Cluster:
    """
    Represents the Physical Edge Cluster + System Rules.
    Now owns the Conflict Matrix and Table III Constants.
    """
    
    # --- TABLE III CONSTANTS ---
    T0 = 100.0      # I2I comm delay (ms)
    W0 = 100e6      # Bandwidth (Hz)
    P_I = 1.0       # Transmit Power (W)
    H_I = 2.0       # Power Gain
    N0_DBM = -174   # Noise (dBm/Hz)

    def __init__(
        self, 
        num_services: int, 
        num_servers: int, 
        max_containers: int,
        conflict_matrix: np.ndarray,
        mu_n: float = 10.0,

        # Optional overrides
        t0: float = None,
        w0: float = None,
        p_i: float = None,
        h_i: float = None,
        N0_dbm: float = None
    ):
        # Dimensions
        self.num_services = num_services
        self.num_servers = num_servers
        self.max_containers = max_containers

        # SYSTEM RULES
        self.conflict_matrix = conflict_matrix 

        # Physics Constants (Instance values or defaults from Table III)
        self.t0 = t0 if t0 is not None else self.T0
        self.w0 = w0 if w0 is not None else self.W0
        self.p_i = p_i if p_i is not None else self.P_I
        self.h_i = h_i if h_i is not None else self.H_I
        
        n0_dbm = N0_dbm if N0_dbm is not None else self.N0_DBM
        self.N0_watts = 10**((n0_dbm - 30) / 10) 
        
        # Workload (Passed per Scenario)
        self.mu_n = mu_n

        # State (Deployment)
        self.matrix = np.zeros((num_services, num_servers), dtype=np.float32)
        self.lookup = {i: [] for i in range(num_services)}
        self.server_loads = np.zeros(num_servers, dtype=np.int32)

    # --- STATE METHODS ---
    def place_replica(self, service_id: int, server_id: int) -> bool:
        if self.server_loads[server_id] >= self.max_containers:
            return False 
        
        self.lookup[service_id].append(server_id)
        self.matrix[service_id][server_id] += (1.0 / self.max_containers)
        self.server_loads[server_id] += 1
        return True

    def get_replicas(self, service_id: int) -> list[int]:
        return self.lookup[service_id]

    def get_observation(self) -> np.ndarray:
        """Returns the matrix for the RL Agent."""
        return self.matrix

    def reset(self):
        self.matrix.fill(0)
        self.server_loads.fill(0)
        for k in self.lookup: self.lookup[k] = []

    # --- PHYSICS METHODS (The "Cluster" knows how fast it is) ---
    def get_conflict_multiplier(self, target_id: int, server_neighbors: list[int]) -> float:
        """
        Calculates how much slower 'target_id' runs given its neighbors.
        Encapsulates the conflict math (Eq 7).
        """
        multiplier = 1.0
        for nbr_id in server_neighbors:
            if nbr_id != target_id:
                try:
                    # Direct Matrix Lookup inside Cluster
                    phi = self.conflict_matrix[target_id][nbr_id]
                except (IndexError, TypeError):
                    phi = 0.0
                multiplier *= (1.0 + phi)
        return multiplier

    def get_uplink_latency(self, data_size_kb: float, users_u: int) -> float:
        """Calculates T_up based on Cluster Bandwidth (Eq 1 & 2)."""
        # Bandwidth slice per user
        w_i_G = (self.w0 / max(1, users_u))
        
        # Shannon-Hartley Rate
        if w_i_G <= 0 or self.N0_watts <= 0: return 1e-9
        snr = (self.p_i * self.h_i) / (self.N0_watts * w_i_G)
        rate_bps = w_i_G * math.log2(1 + snr)
        
        if rate_bps <= 1e-9: return float('inf')
        
        # Transmission Delay
        data_bits = data_size_kb * 1024 * 8
        return (data_bits / rate_bps) * 1000.0

    def get_processing_latency(self, lam: float, num_replicas: int) -> float:
        """Calculates Base T_serv (M/M/1) based on Cluster CPU (Eq 6)."""
        if num_replicas == 0: return float('inf')
        
        lambda_instance = lam / num_replicas
        
        # Check Saturation
        if lambda_instance >= self.mu_n:
            rho = 0.99 # Cap at 99% load
        else:
            rho = lambda_instance / self.mu_n
            
        return (1.0 / (self.mu_n * (1.0 - rho))) * 1000.0

    def get_routing_latency(self, data_size_kb: float, hops: float) -> float:
        """Calculates T_route based on Cluster Network Delay (Eq 3)."""
        # t0 is per Unit Data (assuming MB based on paper trends, or match input unit)
        # Using KB -> MB conversion for safety if t0 is "ms per MB"
        data_mb = data_size_kb / 1024.0
        return data_mb * hops * self.t0
