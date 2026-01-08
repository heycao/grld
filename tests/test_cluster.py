import pytest
import numpy as np
from grld.envs.cluster import Cluster

class TestCluster:
    @pytest.fixture
    def cluster(self):
        # Setup: 8 Services, 5 Servers, Max 4 Containers per Server
        # Realistic conflict: 0.2 among all different services
        num_services = 8
        conflict_matrix = np.full((num_services, num_services), 0.2)
        np.fill_diagonal(conflict_matrix, 0.0)
        return Cluster(num_services=num_services, num_servers=5, max_containers=4, conflict_matrix=conflict_matrix)

    def test_initialization(self, cluster):
        """Test initial state of the cluster."""
        assert cluster.matrix.shape == (8, 5)
        assert np.all(cluster.matrix == 0.0)
        assert cluster.matrix.dtype == np.float32
        
        assert len(cluster.lookup) == 8
        for i in range(8):
            assert cluster.lookup[i] == []
            
        assert cluster.server_loads.shape == (5,)
        assert np.all(cluster.server_loads == 0)

    def test_place_replica_normalization(self, cluster):
        """Test that placing a replica updates the matrix with normalized values."""
        # Max containers is 4. One replica should be 1/4 = 0.25
        service_id = 0
        server_id = 0
        
        success = cluster.place_replica(service_id, server_id)
        assert success is True
        assert cluster.matrix[service_id, server_id] == 0.25
        assert cluster.server_loads[server_id] == 1
        assert cluster.lookup[service_id] == [server_id]

        # Place another one
        cluster.place_replica(service_id, server_id)
        assert cluster.matrix[service_id, server_id] == 0.5
        assert cluster.server_loads[server_id] == 2
        assert cluster.lookup[service_id] == [server_id, server_id]

    def test_place_replica_server_full(self, cluster):
        """Test that placement fails when server is full."""
        service_id = 1
        server_id = 1
        
        # Fill the server (Max 4)
        for _ in range(4):
            assert cluster.place_replica(service_id, server_id) is True
            
        assert cluster.server_loads[server_id] == 4
        assert cluster.matrix[service_id, server_id] == 1.0
        
        # Try to place 5th
        success = cluster.place_replica(service_id, server_id)
        assert success is False
        # State should remain unchanged
        assert cluster.server_loads[server_id] == 4
        assert cluster.matrix[service_id, server_id] == 1.0

    def test_get_replicas(self, cluster):
        """Test retrieval of replica locations."""
        cluster.place_replica(0, 0)
        cluster.place_replica(0, 1)
        
        replicas = cluster.get_replicas(0)
        assert sorted(replicas) == [0, 1]
        
        assert cluster.get_replicas(2) == []

    def test_get_observation(self, cluster):
        """Test RL observation retrieval."""
        cluster.place_replica(0, 0)
        obs = cluster.get_observation()
        
        assert isinstance(obs, np.ndarray)
        assert obs.shape == (8, 5)
        assert obs[0, 0] == 0.25

    def test_reset(self, cluster):
        """Test resetting the cluster."""
        cluster.place_replica(0, 0)
        cluster.reset()
        
        assert np.all(cluster.matrix == 0.0)
        assert np.all(cluster.server_loads == 0)
        for i in range(8):
            assert cluster.lookup[i] == []

    def test_physics_uplink_latency(self, cluster):
        """Test uplink latency calculation."""
        # data_size_kb=100, users_u=10
        latency = cluster.get_uplink_latency(100, 10)
        assert latency > 0
        assert np.isfinite(latency)

    def test_physics_processing_latency(self, cluster):
        """Test processing latency calculation."""
        # lam=5 req/s, num_replicas=2 => 2.5 req/s per instance
        # mu_n=10 => rho = 0.25
        # 1 / (10 * 0.75) = 1/7.5 = 0.133s = 133.33ms
        latency = cluster.get_processing_latency(5.0, 2)
        assert pytest.approx(latency, rel=1e-3) == 133.333

    def test_physics_routing_latency(self, cluster):
        """Test routing latency calculation."""
        # data_size_kb=1024 (1MB), hops=2, t0=100ms/MB
        # 1 * 2 * 100 = 200ms
        latency = cluster.get_routing_latency(1024, 2)
        assert latency == 200.0
