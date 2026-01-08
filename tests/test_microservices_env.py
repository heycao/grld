import pytest
import numpy as np
import pickle
import os
from grld.envs.microservices_env import MicroservicesEnv

@pytest.fixture
def mock_dataset_path(tmp_path):
    dataset = [
        {"num_services": 10, "qos_limit": 1200, "conflict_coef_threshold": 0.2, "conflict_matrix": np.zeros((10, 10)), "graphs_data": []},
        {"num_services": 10, "qos_limit": 1500, "conflict_coef_threshold": 0.2, "conflict_matrix": np.zeros((10, 10)), "graphs_data": []},
        {"num_services": 20, "qos_limit": 1200, "conflict_coef_threshold": 0.5, "conflict_matrix": np.zeros((20, 20)), "graphs_data": []},
    ]
    path = tmp_path / "test_dataset.pkl"
    with open(path, "wb") as f:
        pickle.dump(dataset, f)
    return str(path)

def test_load_and_filter_dataset_all(mock_dataset_path):
    env = MicroservicesEnv(dataset_path=mock_dataset_path)
    assert len(env.dataset) == 3

def test_load_and_filter_dataset_by_service_count(mock_dataset_path):
    env = MicroservicesEnv(dataset_path=mock_dataset_path, service_count=10)
    assert len(env.dataset) == 2
    for item in env.dataset:
        assert item["num_services"] == 10

def test_load_and_filter_dataset_by_qos(mock_dataset_path):
    env = MicroservicesEnv(dataset_path=mock_dataset_path, qos_limit=1200)
    assert len(env.dataset) == 2
    for item in env.dataset:
        assert item["qos_limit"] == 1200

def test_load_and_filter_dataset_by_conflict(mock_dataset_path):
    env = MicroservicesEnv(dataset_path=mock_dataset_path, conflict_threshold=0.2)
    assert len(env.dataset) == 2
    for item in env.dataset:
        assert abs(item["conflict_coef_threshold"] - 0.2) < 1e-5

def test_load_and_filter_dataset_combined(mock_dataset_path):
    env = MicroservicesEnv(dataset_path=mock_dataset_path, service_count=10, qos_limit=1200, conflict_threshold=0.2)
    assert len(env.dataset) == 1
    assert env.dataset[0]["num_services"] == 10
    assert env.dataset[0]["qos_limit"] == 1200

def test_load_and_filter_dataset_no_matches(mock_dataset_path):
    with pytest.raises(ValueError, match="No scenarios found with the provided filters!"):
        MicroservicesEnv(dataset_path=mock_dataset_path, service_count=99)

def test_env_reset(mock_dataset_path):
    env = MicroservicesEnv(dataset_path=mock_dataset_path, service_count=10)
    obs, info = env.reset()
    assert isinstance(obs, np.ndarray)
    assert obs.shape == (10, 9)
    assert np.all(obs == 0)
    assert env.cluster is not None
    assert env.cluster.num_services == 10
    assert env.cluster.num_servers == 9

def test_env_observation_shape(mock_dataset_path):
    env = MicroservicesEnv(dataset_path=mock_dataset_path, service_count=10, num_servers=5)
    assert env.observation_space.shape == (10, 5)
    obs, _ = env.reset()
    assert obs.shape == (10, 5)

def test_env_step_action_decoding(mock_dataset_path):
    env = MicroservicesEnv(dataset_path=mock_dataset_path, service_count=10, num_servers=9)
    env.reset()
    
    # Action 0 -> Svc 0, Server 0
    # Action 9 -> Svc 1, Server 0
    # Action 89 -> Svc 9, Server 8
    
    obs, reward, done, truncated, info = env.step(0)
    assert info['service_id'] == 0
    assert info['server_id'] == 0
    
    obs, reward, done, truncated, info = env.step(9)
    assert info['service_id'] == 1
    assert info['server_id'] == 0
    
    obs, reward, done, truncated, info = env.step(89)
    assert info['service_id'] == 9
    assert info['server_id'] == 8

def test_env_step_state_update(mock_dataset_path):
    env = MicroservicesEnv(dataset_path=mock_dataset_path, service_count=10, num_servers=9, max_containers=3)
    env.reset()
    
    # Place Svc 0 on Server 1
    action = 0 * 9 + 1
    obs, reward, done, truncated, info = env.step(action)
    
    # Observation is normalized matrix (Services x Servers)
    # Value should be 1/3
    assert abs(obs[0][1] - 1.0/3.0) < 1e-5
    assert env.cluster.server_loads[1] == 1
    # Intermediate step reward should be -1.0
    assert reward == -1.0

def test_full_server_penalty(mock_dataset_path):
    # Max 1 container per server
    env = MicroservicesEnv(dataset_path=mock_dataset_path, service_count=10, num_servers=9, max_containers=1, penalty_lambda=15.0)
    env.reset()
    
    # Fill server 0
    env.step(0 * 9 + 0) # Svc 0 on Srv 0
    
    # Try placing another service on Srv 0
    obs, reward, done, truncated, info = env.step(1 * 9 + 0) # Svc 1 on Srv 0
    
    assert not info['success']
    # Should get -1.0 (intermediate) - 15.0 (penalty) = -16.0
    assert reward == -1.0 - 15.0

def test_terminal_reward_calculation(mock_dataset_path):
    # Set max_steps small for quick testing
    env = MicroservicesEnv(dataset_path=mock_dataset_path, service_count=10, num_servers=9, max_steps=2, penalty_lambda=10.0)
    env.reset()
    
    # Step 1: Place Svc 0 on Srv 0
    obs, reward, done, truncated, info = env.step(0 * 9 + 0)
    assert not done
    assert reward == -1.0
    
    # Step 2: Place Svc 1 on Srv 1 -> Terminal
    obs, reward, done, truncated, info = env.step(1 * 9 + 1)
    assert done
    
    # Terminal rewards:
    # 1. Base Reward = satisfied_count - steps_taken
    #    In mock dataset, satisfied_count = 0 (no graphs)
    #    Steps = 2
    #    Base = 0 - 2 = -2.0
    # 2. Application Penalty = missing_services * penalty_lambda
    #    Services = 10, deployed = 2 (Svc 0 and 1), missing = 8
    #    Penalty = 8 * 10.0 = 80.0
    # Total Reward = -2.0 - 80.0 = -82.0
    assert reward == -82.0

def test_termination_on_max_steps(mock_dataset_path):
    env = MicroservicesEnv(dataset_path=mock_dataset_path, service_count=10, num_servers=9, max_steps=5)
    env.reset()
    
    for i in range(4):
        obs, reward, done, truncated, info = env.step(i)
        assert not done
        
    obs, reward, done, truncated, info = env.step(4)
    assert done
