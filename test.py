import numpy as np
import robosuite as suite
from policies import *

env = suite.make(
    env_name="Door",
    robots="Panda",
    has_renderer=True,
    has_offscreen_renderer=False,
    use_camera_obs=False,
    horizon=5000,
)

print("=== DoorPolicy debug run ===\n")

for ep in range(5):
    print(f"\n{'='*60}\nEpisode {ep+1}/5\n{'='*60}")
    obs = env.reset()
    policy = DoorPolicy(obs)

    while True:
        action = policy.get_action(obs)
        obs, reward, done, info = env.step(action)  # take action in the environment
        
        env.render()  # render on display
        if reward == 1.0 or done: break
