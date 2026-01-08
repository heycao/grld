import argparse
import pickle
import numpy as np
import os
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import EvalCallback, StopTrainingOnNoModelImprovement
from stable_baselines3.common.monitor import Monitor
from grld.envs.microservices_env import MicroservicesEnv
from grld.agents.random_agent import RandomAgent
from tqdm import tqdm

def load_dataset(path):
    with open(path, "rb") as f:
        return pickle.load(f)

def print_dataset_info(dataset):
    print("="*30)
    print("      DATASET CONFIG      ")
    print("="*30)
    print(f"Num Scenarios: {len(dataset)}")
    if len(dataset) > 0:
        first_scenario = dataset[0]
        matrix = first_scenario["conflict_matrix"]
        specs = first_scenario["graph_specs"]
        
        num_services = len(matrix)
        num_graphs = len(specs)
        qos_limit = specs[0]["qos_limit_ms"] if len(specs) > 0 else "N/A"
        
        print(f"Num Services:  {num_services}")
        print(f"Num Graphs:    {num_graphs}")
        print(f"QoS Limit:     {qos_limit} ms")
    print("="*30)
    print("")

def run_training(args):
    dataset = load_dataset(args.dataset)
    print_dataset_info(dataset)
    print(f"Starting Training on {len(dataset)} scenarios with {args.num_servers} servers...")
    
    # 1. Create Training Env
    env = MicroservicesEnv(dataset=dataset, num_servers=args.num_servers, max_containers=args.max_containers)
    env = Monitor(env) # Wrap for stats
    
    # 2. Create Eval Env
    if args.eval_dataset:
        print(f"Loading Validation Dataset from {args.eval_dataset}...")
        eval_data = load_dataset(args.eval_dataset)
        print_dataset_info(eval_data)
    else:
        print("No validation dataset provided. Using training dataset for evaluation (WARNING: potential overfitting).")
        eval_data = dataset

    eval_env = MicroservicesEnv(dataset=eval_data, num_servers=args.num_servers, max_containers=args.max_containers)
    eval_env = Monitor(eval_env)
    
    # 3. Setup Callbacks
    # Stop if no improvement after 'patience' evaluations
    stop_train_callback = StopTrainingOnNoModelImprovement(
        max_no_improvement_evals=args.patience, 
        min_evals=5, 
        verbose=1
    )
    
    # Evaluate every 'eval_freq' steps
    # Save best model to a temporary folder or same dir
    save_path = os.path.dirname(args.model_path)
    if not save_path: save_path = "."
    
    eval_callback = EvalCallback(
        eval_env, 
        callback_on_new_best=stop_train_callback,
        best_model_save_path=save_path,
        log_path=save_path,
        eval_freq=args.eval_freq,
        deterministic=True,
        render=False,
        verbose=1
    )

    model = DQN("MlpPolicy", env, verbose=1, learning_rate=args.learning_rate)
    
    # 4. Train
    model.learn(total_timesteps=args.steps, log_interval=args.log_interval, callback=eval_callback)
    
    # 5. Save Final Model (Note: The BEST model is saved by callback as 'best_model.zip')
    model.save(args.model_path)
    print(f"Final Model saved to {args.model_path}")
    print(f"Best Model saved to {os.path.join(save_path, 'best_model.zip')} (during training)")

def run_evaluation(args):
    dataset = load_dataset(args.dataset)
    print_dataset_info(dataset)
    env = MicroservicesEnv(dataset=dataset, num_servers=args.num_servers, max_containers=args.max_containers)
    
    # Load Agent
    if args.agent_type == "dqn":
        dqn_model = DQN.load(args.model_path)
        agent = dqn_model
        is_sb3 = True
        print("Loaded DQN Agent.")
    else:
        agent = RandomAgent(env.action_space)
        is_sb3 = False
        print("Using Random Agent.")

    qos_scores = []
    container_counts = []
    
    # Rigorous Evaluation Loop
    # Iterate through exactly the scenarios in the test set
    count = len(dataset)
    print(f"Evaluating on {count} fixed test scenarios...")
    
    for i in tqdm(range(count), desc="Evaluating Scenarios"):
        obs, _ = env.reset(options={"scenario_idx": i})
        terminated = False
        truncated = False
        
        while not (terminated or truncated):
            if is_sb3:
                action, _ = agent.predict(obs, deterministic=True)
                action = int(action)
            else:
                action = agent.predict(obs)
                
            obs, reward, terminated, truncated, info = env.step(action)
            
            if terminated or truncated:
                qos_scores.append(info.get("satisfied", 0))
                container_counts.append(info.get("deployed_containers", 0))

    print(f"Mean QoS Satisfaction: {np.mean(qos_scores):.2f} ± {np.std(qos_scores):.2f}")
    if container_counts:
        print(f"Deployed Containers:   {np.mean(container_counts):.2f} (Min: {np.min(container_counts)}, Max: {np.max(container_counts)})")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GRLD Experiment Runner")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Train Command
    train_parser = subparsers.add_parser("train")
    train_parser.add_argument("--dataset", type=str, required=True, help="Path to training dataset.pkl")
    train_parser.add_argument("--eval_dataset", type=str, default=None, help="Path to validation/test dataset.pkl (optional)")
    train_parser.add_argument("--steps", type=int, default=16000)
    train_parser.add_argument("--model_path", type=str, default="dqn_model")
    train_parser.add_argument("--learning_rate", type=float, default=0.00005, help="DQN learning rate")
    train_parser.add_argument("--num_servers", type=int, default=5, help="Number of servers")
    train_parser.add_argument("--max_containers", type=int, default=3, help="Max containers per server")
    train_parser.add_argument("--log_interval", type=int, default=100, help="Logging interval for SB3")
    train_parser.add_argument("--patience", type=int, default=10, help="Early stopping patience (eval intervals)")
    train_parser.add_argument("--eval_freq", type=int, default=5000, help="Evaluation frequency (steps)")

    # Eval Command
    eval_parser = subparsers.add_parser("eval")
    eval_parser.add_argument("--dataset", type=str, required=True, help="Path to test dataset.pkl")
    eval_parser.add_argument("--agent_type", type=str, choices=["dqn", "random"], default="dqn")
    eval_parser.add_argument("--model_path", type=str, default="dqn_model")
    eval_parser.add_argument("--num_servers", type=int, default=5, help="Number of servers")
    eval_parser.add_argument("--max_containers", type=int, default=3, help="Max containers per server")

    args = parser.parse_args()

    if args.command == "train":
        run_training(args)
    elif args.command == "eval":
        run_evaluation(args)
