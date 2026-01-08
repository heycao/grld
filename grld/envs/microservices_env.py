import gymnasium as gym
import numpy as np
import pickle
import random
from gymnasium import spaces

from grld.envs.cluster import Cluster
from grld.envs.qos_model import QoSModel

class MicroservicesEnv(gym.Env):
    """
    RL Environment for Microservice Placement.
    Implements the GRLD Reward Function (Eq. 18) and Constraints.
    """
    metadata = {'render.modes': ['human']}

    def __init__(
        self,
        dataset_path: str,
        service_count: int = None,  
        qos_limit: int = None,
        conflict_threshold: float = 0.2,
        num_servers: int = 9,
        max_containers: int = 3,
        seed: int = 42,
        penalty_lambda: float = 1, # Penalty for constraints (lambda_1)
        shuffle: bool = True  # <--- NEW ARGUMENT
    ):
        super(MicroservicesEnv, self).__init__()
        
        # 1. Load Data
        self.dataset = self._load_and_filter_dataset(
            dataset_path, service_count, qos_limit, conflict_threshold
        )
        if len(self.dataset) == 0:
            raise ValueError("No workloads found with the provided filters!")
            
        self.shuffle = shuffle

        # 2. Constraints & Constants
        self.num_servers = num_servers
        self.max_containers = max_containers
        self.penalty_lambda = penalty_lambda
        
        if service_count is None:
            self.num_services = self.dataset[0]['num_services']
        else:
            self.num_services = service_count

        # 3. Spaces
        self.action_space = spaces.Discrete(self.num_services * self.num_servers)
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, 
            shape=(self.num_services, self.num_servers), 
            dtype=np.float32
        )

        # 4. State
        self.current_workload_idx = 0
        self.cluster = None
        self.active_graphs = []
        self.qos_model = QoSModel()
        self.steps_taken = 0 
        
        self.seed(seed)

    def seed(self, seed=None):
        random.seed(seed)
        np.random.seed(seed)
        return [seed]

    def _load_and_filter_dataset(self, path, svc_count, qos, conflict):
        with open(path, "rb") as f:
            raw_data = pickle.load(f)
        filtered = []
        for workload in raw_data:
            if svc_count is not None and workload['num_services'] != svc_count: continue
            if qos is not None and workload['qos_limit'] != qos: continue
            if conflict is not None and abs(workload.get('conflict_coef_threshold', 0) - conflict) > 1e-5: continue
            filtered.append(workload)
        return filtered

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None: self.seed(seed)
            
        # 1. Load Scenario
        if self.shuffle:
            # Training Mode: Pick Randomly
            workload = random.choice(self.dataset)
        else:
            # Testing Mode: Pick Sequentially (Cycle)
            workload = self.dataset[self.current_workload_idx]
            self.current_workload_idx = (self.current_workload_idx + 1) % len(self.dataset)
        
        self.active_graphs = workload.get('graphs_data', [])
        
        # 2. Init Cluster
        self.cluster = Cluster(
            num_services=self.num_services,
            num_servers=self.num_servers,
            max_containers=self.max_containers,
            conflict_matrix=workload['conflict_matrix']
        )
        self.cluster.reset()
        
        # 3. Reset Counters
        self.steps_taken = 0
        
        return self.cluster.get_observation(), {}

    def step(self, action):
        """
        Executes action, checks QoS, returns Gymnasium 5-tuple.
        """
        self.steps_taken += 1
        
        # 1. Decode & Execute
        svc_id = action // self.num_servers
        srv_id = action % self.num_servers
        
        # place_replica returns False if server is full
        success = self.cluster.place_replica(svc_id, srv_id)
        
        # 2. Evaluate QoS IMMEDIATELY
        satisfied_count, _ = self.qos_model.evaluate(self.cluster, self.active_graphs)
        
        # 3. Calculate Reward
        # Base: (Satisfied - 1.0). 
        #   0 Satisfied -> -1.0 (Time Penalty)
        #   4 Satisfied -> +3.0 (Success Bonus)
        reward = float(satisfied_count) - 1.0
        
        # Penalty for Invalid Move (Full Server)
        if not success:
            reward -= 1.0
            
        # 4. Determine Status Flags
        all_satisfied = (satisfied_count == len(self.active_graphs))
        
        # Check if all servers are full (Deadlock)
        cluster_full = np.all(self.cluster.server_loads >= self.cluster.max_containers)
        
        if cluster_full and not all_satisfied:
            reward -= 1.0
            
        # --- GYMNASIUM LOGIC ---
        
        # TERMINATED: Natural end of episode (Win or Die)
        terminated = all_satisfied or cluster_full
        
        # TRUNCATED: Artificial end (Time Limit)
        # Only True if we hit the limit AND we weren't going to terminate anyway
        timeout = (self.steps_taken >= 100)
        truncated = timeout and not terminated

        info = {
            'success': success,
            'steps': self.steps_taken,
            'satisfied': satisfied_count,
            'all_satisfied': all_satisfied,
            'cluster_full': cluster_full
        }
        
        # Return 5 values: obs, reward, terminated, truncated, info
        return self.cluster.get_observation(), reward, terminated, truncated, info

    def render(self, mode='human'):
        print(f"\n--- Cluster State (Load) ---")
        if self.cluster:
            print(self.cluster.server_loads)
        else:
            print("Cluster not initialized.")
