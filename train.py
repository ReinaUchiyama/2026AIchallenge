from stable_baselines3 import SAC
from racing_env import RacingEnv
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.callbacks import (
    CheckpointCallback,
    EvalCallback,
    )

def main():
    # 1. 環境の生成 (1つだけ生成する)
    env = RacingEnv()

    # 2. ネットワーク構造の定義
    policy_kwargs = dict(
        net_arch=dict(
            pi=[256, 256],
            qf=[256, 256]
        )
    )

    # 3. SACモデルの定義 (バッチサイズと学習開始タイミングを最適化)
    model = SAC(
        "MlpPolicy",
        env,
        policy_kwargs=policy_kwargs,
        verbose=1,
        device="cuda",
        tensorboard_log="./logs/",
        learning_rate=3e-4,
        buffer_size=100000,
        learning_starts=5000,  # 最初の5000歩はランダム行動でバッファを貯める（重要）
        batch_size=256,        # 1024から256に落として安定化
    )


    # 4. チェックポイント保存の設定
    checkpoint_callback = CheckpointCallback(
        save_freq=50000,
        save_path="./checkpoints/",
        name_prefix="sac_f1tenth"
    )

    eval_callback = EvalCallback(
    RacingEnv(),
    best_model_save_path="./best_model/",
    log_path="./eval_logs/",
    eval_freq=100000,
    deterministic=True,
    render=False,
    n_eval_episodes=5,
)

    print("学習を開始します。ログフォルダを確認し、古いデータがある場合は削除してください。")
    
    # 5. 学習の実行 (干渉を防ぐため eval_callback は一旦除外)
    model.learn(
        total_timesteps=2500000,
        callback=[checkpoint_callback, eval_callback]
    )

    # 6. モデルの保存
    model.save("sac_f1tenth_final")
    print("学習が正常に終了し、モデルが保存されました！")

if __name__ == "__main__":
    main()