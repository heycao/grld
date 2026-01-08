import pytest
import numpy as np
from grld.envs.microservices_env import MicroservicesEnv
from grld.agents.random_agent import RandomAgent

def evaluate_agent(env, agent, num_episodes=5):
    qos_satisfactions = []
    overhead_history = []  # Track total containers used per episode
    containers_per_server_history = []

    for episode in range(num_episodes):
        obs, info = env.reset()
        terminated = False
        truncated = False
        step_count = 0
        max_steps = 100 
        
        while not (terminated or truncated) and step_count < max_steps:
            action = agent.predict(obs)
            obs, reward, terminated, truncated, info = env.step(action)
            step_count += 1
            
            if step_count >= max_steps:
                truncated = True
            
            if terminated or truncated:
                # 1. Capture QoS Score
                qos_satisfactions.append(info.get("satisfied", 0))
                
                # 2. Capture Total Deployment Overhead (Eq 10)
                # Sum of all containers across all servers
                total_containers = sum(len(node.services) for node in env.simulator.registry.nodes.values())
                overhead_history.append(total_containers)
                
                # Capture per-server counts for detail view
                server_counts = []
                for i in range(env.NUM_SERVERS):
                    node = env.simulator.registry.nodes.get(f"Node_{i}")
                    count = len(node.services) if node else 0
                    server_counts.append(count)
                containers_per_server_history.append(server_counts)

    metrics = {
        "qos_mean": np.mean(qos_satisfactions) if qos_satisfactions else 0,
        "qos_std": np.std(qos_satisfactions) if qos_satisfactions else 0,
        "qos_max": np.max(qos_satisfactions) if qos_satisfactions else 0,
        "qos_min": np.min(qos_satisfactions) if qos_satisfactions else 0,
        "overhead_mean": np.mean(overhead_history) if overhead_history else 0,
        "overhead_std": np.std(overhead_history) if overhead_history else 0,
        "avg_containers": np.mean(containers_per_server_history, axis=0) if containers_per_server_history else []
    }

    print(f"\n--- Evaluation Results ({num_episodes} Episodes) ---")
    print(f"QoS Satisfaction: {metrics['qos_mean']:.2f} ± {metrics['qos_std']:.2f}")
    print(f"Deployment Overhead: {metrics['overhead_mean']:.2f} ± {metrics['overhead_std']:.2f} containers")
    
    print("\nDetailed Containers per Server (Last Step of Each Episode):")
    for i, counts in enumerate(containers_per_server_history):
        print(f"  Episode {i+1}: {counts} (Total: {sum(counts)})")

    print(f"\nAvg Containers per Server: {metrics['avg_containers']}")
    print("-" * 30)
    
    return metrics

def test_random_agent_performance():
    """
    Evaluates the RandomAgent under strict constraints.
    Since it's random, we don't assert specific high performance, 
    but we ensure the evaluation loop runs and returns valid stats.
    """
    env = MicroservicesEnv(
        num_servers=5, 
        num_services=8, 
        qos_constraint=1200,
        max_containers=3 
    )
    agent = RandomAgent(env.action_space)
    
    stats = evaluate_agent(env, agent, num_episodes=5)
    
    # Basic assertions to ensure it ran
    assert "qos_mean" in stats
    assert "qos_max" in stats
    assert "overhead_mean" in stats
    
    # With these strict constraints, RandomAgent is expected to fail often (0 satisfaction)
    # But we check that it didn't crash
    assert stats["qos_max"] >= 0
