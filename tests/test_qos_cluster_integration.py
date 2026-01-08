import pytest
import numpy as np
from grld.envs.cluster import Cluster
from grld.envs.qos_model import QoSModel
from grld.envs.call_graph import CallGraph

def get_realistic_cluster(num_services=8, num_servers=5):
    conflict_matrix = np.full((num_services, num_services), 0.2)
    np.fill_diagonal(conflict_matrix, 0.0)
    return Cluster(num_services=num_services, num_servers=num_servers, max_containers=4, conflict_matrix=conflict_matrix)

def test_qos_model_integration_realistic():
    # Setup Realistic Cluster
    cluster = get_realistic_cluster()
    qos_model = QoSModel()
    
    # Place replicas for a call graph of 3 services
    # Svc_0 on Server_0
    # Svc_1 on Server_1
    # Svc_2 on Server_2
    cluster.place_replica(0, 0)
    cluster.place_replica(1, 1)
    cluster.place_replica(2, 2)
    
    # Mock CallGraph from Table III ranges
    cg = CallGraph(
        id=0,
        flow_matrix=np.array([
            [0, 1, 0],
            [0, 0, 1],
            [0, 0, 0]
        ]),
        qos_limit_ms=1500,
        data_size_kb=1000,
        users_u=4
    )
    
    # Evaluate
    count, details = qos_model.evaluate(cluster, [cg])
    
    # With no conflicts (on different servers), it should likely be satisfied
    assert count == 1
    assert details["Graph_0"]["satisfied"] is True

def test_qos_model_conflict_impact_realistic():
    # Setup Realistic Cluster
    cluster = get_realistic_cluster()
    qos_model = QoSModel()
    
    # Place Svc_0 and Svc_1 on SAME Server to trigger conflict
    cluster.place_replica(0, 0)
    cluster.place_replica(1, 0)
    
    cg = CallGraph(
        id=0,
        flow_matrix=np.array([[0, 1], [0, 0]]),
        qos_limit_ms=1000,
        data_size_kb=500,
        users_u=2 
    )
    # Target: lam=8.0 (set manually to avoid integer rounding if any in CallGraph)
    cg.lam = 8.0
    
    # Base Processing Latency (mu=10, lam=8 => rho=0.8): 1/(10*0.2) = 1/2s = 500ms
    # Conflict: (1+0.2) = 1.2x
    # Total per service: 500 * 1.2 = 600ms
    # Path: Svc_0 -> Svc_1 = 600 + 600 = 1200ms
    # QoS Limit: 1000ms
    
    count, details = qos_model.evaluate(cluster, [cg])
    
    assert count == 0
    assert details["Graph_0"]["satisfied"] == False

def test_qos_model_scaling_impact():
    cluster = get_realistic_cluster()
    qos_model = QoSModel()
    
    # Scenario: 2 Replicas of Svc_0 vs 1 Replica
    # Svc_0 (1 rep) on Server 0
    cluster.place_replica(0, 0)
    
    cg = CallGraph(
        id=0,
        flow_matrix=np.array([[0]]),
        qos_limit_ms=500,
        data_size_kb=100,
        users_u=2
    )
    # Actually, lam = float(users_u). Let's use 9 for 0.9 rho
    # (Note: previous test used 9.5 for lambda directly)
    
    # Wait, CallGraph.lam = float(users_u). If I want lam=9.5, I should set users_u=9.5?
    # CallGraph expects int users_u, but let's see.
    cg.lam = 9.5 
    
    # Latency with 1 replica: rho=0.95 => 1/(10*0.05) = 2s = 2000ms
    count, details = qos_model.evaluate(cluster, [cg])
    assert details["Graph_0"]["satisfied"] == False
    
    # Add second replica: rho = 9.5/2 / 10 = 0.475
    # 1 / (10 * (1-0.475)) = 1 / 5.25 = 0.19s = 190ms
    cluster.place_replica(0, 1)
    count, details = qos_model.evaluate(cluster, [cg])
    assert details["Graph_0"]["satisfied"] is True
