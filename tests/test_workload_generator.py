import numpy as np
import pytest
from scripts.generate_workloads import WorkloadGenerator
from grld.envs.call_graph import CallGraph

def test_generate_dag_properties():
    gen = WorkloadGenerator(num_servers=9, max_containers=3, conflict_density=0.2)
    num_nodes = 6
    flow = gen.generate_dag(num_nodes)
    
    assert flow.shape == (num_nodes, num_nodes)
    # Check if it's a DAG (no cycles, upper triangular if identity-sorted)
    # The current implementation forces u < v
    assert np.all(np.tril(flow) == 0)
    # Check connectivity: at least some edges if num_nodes > 1
    if num_nodes > 1:
        assert np.sum(flow) > 0

def test_generate_conflict_matrix():
    gen = WorkloadGenerator(num_servers=9, max_containers=3, conflict_density=0.2)
    num_nodes = 8
    matrix = gen.generate_conflict_matrix(num_nodes)
    
    assert matrix.shape == (num_nodes, num_nodes)
    assert np.all(matrix == matrix.T) # Symmetric
    assert np.all(np.diag(matrix) == 0) # No self-conflict

def test_check_solvability():
    # This might be tricky without a full mock, but let's test the interface
    gen = WorkloadGenerator(num_servers=9, max_containers=3, conflict_density=0.2)
    num_svc = 6
    
    # Create a simple chain DAG
    flow = np.zeros((num_svc, num_svc))
    for i in range(num_svc - 1):
        flow[i][i+1] = 1.0
        
    cg = CallGraph(
        id=0,
        flow_matrix=flow,
        qos_limit_ms=5000, # Very loose
        data_size_kb=100,
        users_u=2
    )
    
    from grld.envs.cluster import Cluster
    conflict_matrix = gen.generate_conflict_matrix(num_svc)
    cluster = Cluster(
        num_services=num_svc,
        num_servers=9,
        max_containers=3,
        conflict_matrix=conflict_matrix
    )
    
    solvable = gen.check_solvability(cluster, [cg])
    assert isinstance(solvable, bool)
    assert solvable is True # Loose QoS should be solvable

def test_generate_workloads_output():
    gen = WorkloadGenerator(num_servers=4, max_containers=2, conflict_density=0.1)
    dataset = gen.generate_workloads(
        qos_limits=[2000],
        service_counts=[4],
        samples_per_combo=1
    )
    
    assert len(dataset) == 1
    assert "qos_limit" in dataset[0]
    assert "num_services" in dataset[0]
    assert "conflict_matrix" in dataset[0]
    assert "graphs_data" in dataset[0]
    assert len(dataset[0]["graphs_data"]) == 4
