import os
import numpy as np
import gymnasium as gym
import pickle
from stable_baselines3 import DQN
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, StopTrainingOnNoModelImprovement
from stable_baselines3.common.evaluation import evaluate_policy

class DetailedLogCallback(BaseCallback):
    def __init__(self, verbose=0):
        super().__init__(verbose)
        self.episode_placement_success = []
        self.episode_goal_reached = []
        self.episode_satisfied = []

    def _on_step(self) -> bool:
        dones = self.locals['dones']
        infos = self.locals['infos']
        
        for idx, done in enumerate(dones):
            if done:
                info = infos[idx]
                
                # 1. Placement Success (Last Action Validity)
                if 'success' in info:
                    self.episode_placement_success.append(info['success'])
                    
                # 2. Goal Reached (All Constraints Met)
                if 'all_satisfied' in info:
                    self.episode_goal_reached.append(info['all_satisfied'])
                
                # 3. Satisfied Count
                if 'satisfied' in info:
                    self.episode_satisfied.append(info['satisfied'])
                    
        return True

    def _on_rollout_end(self) -> None:
        # Log Metrics
        if len(self.episode_placement_success) > 0:
            placement_rate = np.mean(self.episode_placement_success)
            self.logger.record("rollout/placement_success_rate", placement_rate)
            self.episode_placement_success = [] 
            
        if len(self.episode_goal_reached) > 0:
            goal_rate = np.mean(self.episode_goal_reached)
            self.logger.record("rollout/goal_reached_rate", goal_rate)
            self.episode_goal_reached = []
            
        if len(self.episode_satisfied) > 0:
            sat_mean = np.mean(self.episode_satisfied)
            sat_std = np.std(self.episode_satisfied)
            self.logger.record("rollout/satisfied_mean", sat_mean)
            self.logger.record("rollout/satisfied_std", sat_std)
            self.episode_satisfied = []

# Import your environment
from grld.envs.microservices_env import MicroservicesEnv

def make_env(dataset_path, service_count, **kwargs):
    """
    Utility to instantiate the env and wrap it with Monitor 
    (required for SB3 to track mean rewards).
    """
    def _init():
        env = MicroservicesEnv(
            dataset_path=dataset_path,
            service_count=service_count,
            # Pass other args like num_servers if different from default
            **kwargs
        )
        return Monitor(env, info_keywords=("success", "satisfied", "all_satisfied"))
    return _init

def train():
    # --- CONFIGURATION ---
    TRAIN_DATASET = "data/workloads_train.pkl"
    TEST_DATASET = "data/workloads_test.pkl"
    LOG_DIR = "logs/dqn_baseline/"
    os.makedirs(LOG_DIR, exist_ok=True)

    # Filter Params (Must match what you generated)
    SERVICE_COUNT = 6 
    NUM_SERVERS = 5
    TOTAL_TIMESTEPS = 100_000 
    
    # 1. Create Environments
    # We use DummyVecEnv for standard sequential execution
    train_env = DummyVecEnv([make_env(TRAIN_DATASET, SERVICE_COUNT, num_servers=NUM_SERVERS, qos_limit=2000, shuffle=True) ])
    eval_env = DummyVecEnv([make_env(TEST_DATASET, SERVICE_COUNT, num_servers=NUM_SERVERS, qos_limit=2000, shuffle=False) ])

    # 2. Setup Callbacks
    # Save the best model based on evaluation performance
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=LOG_DIR,
        log_path=LOG_DIR,
        eval_freq=1000,
        deterministic=True,
        render=False,
        callback_on_new_best=StopTrainingOnNoModelImprovement(max_no_improvement_evals=10, min_evals=10, verbose=1)
    )
    
    log_callback = DetailedLogCallback()
    callback = CallbackList([eval_callback, log_callback])

    # 3. Initialize DQN Agent
    # Policy: "MlpPolicy" flattens the matrix input. 
    # If you viewed the matrix as an image, you would use "CnnPolicy".
    model = DQN(
        "MlpPolicy", 
        train_env, 
        verbose=1,
        learning_rate=5e-5,
        batch_size=128
    )

    # 4. Train
    print(f"Starting training for {TOTAL_TIMESTEPS} steps...")
    model.learn(total_timesteps=TOTAL_TIMESTEPS, callback=callback, log_interval=10000)
    
    # 5. Save Final Model
    model.save(os.path.join(LOG_DIR, "final_dqn_model"))
    print("Training Complete. Model saved.")
    
    # 6. Evaluate Best Model
    print("Loading best model for final evaluation...")
    best_model_path = os.path.join(LOG_DIR, "best_model.zip")
    if os.path.exists(best_model_path):
        best_model = DQN.load(best_model_path)
        mean_reward, std_reward = evaluate_policy(best_model, eval_env, n_eval_episodes=10)
        print(f"Best Model Evaluation: Mean Reward = {mean_reward} +/- {std_reward}")
    else:
        print("Best model not found (maybe eval frequency wasn't hit?). Evaluating final model...")
        mean_reward, std_reward = evaluate_policy(model, eval_env, n_eval_episodes=10)
        print(f"Final Model Evaluation: Mean Reward = {mean_reward} +/- {std_reward}")

if __name__ == "__main__":
    train()
