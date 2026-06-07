from racing_env import RacingEnv

env = RacingEnv()

obs, info = env.reset()

print(obs.shape)