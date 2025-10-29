import os
import sys
import traci # SUMOとPythonを連携させるためのライブラリ
import time
import random
import numpy as np
from collections import deque # リプレイバッファ用のデータ構造

# --- PyTorchライブラリのインポート ---
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

# --- グラフ描画ライブラリのインポート ---
import matplotlib.pyplot as plt

# SUMOの環境変数が設定されているか確認
if 'SUMO_HOME' in os.environ:
    tools = os.path.join(os.environ['SUMO_HOME'], 'tools')
    sys.path.append(tools)
else:
    sys.exit("please declare environment variable 'SUMO_HOME'")

# --- SUMOシミュレーション設定 ---
# GUIをオフにして学習を高速化
use_gui = False
if use_gui:
    sumo_binary = os.path.join(os.environ['SUMO_HOME'], 'bin', 'sumo-gui.exe') # Windows
    # sumo_binary = os.path.join(os.environ['SUMO_HOME'], 'bin', 'sumo-gui') # Mac/Linux
else:
    sumo_binary = os.path.join(os.environ['SUMO_HOME'], 'bin', 'sumo.exe') # Windows
    # sumo_binary = os.path.join(os.environ['SUMO_HOME'], 'bin', 'sumo') # Mac/Linux

# sumo_cmd はメイン実行部で設定します
sumo_cmd = []

# --- 信号機・レーンの設定 ---
TRAFFIC_LIGHT_ID = "center"
PHASE_NS_GREEN = 0  # North-South Green (南北 緑)
PHASE_EW_GREEN = 2  # East-West Green (東西 緑)

INCOMING_LANES = {
    "north": ["N_to_C_0", "N_to_C_1", "N_to_C_2"],
    "south": ["S_to_C_0", "S_to_C_1", "S_to_C_2"],
    "east":  ["E_to_C_0", "E_to_C_1", "E_to_C_2"],
    "west":  ["W_to_C_0", "W_to_C_1", "W_to_C_2"],
}
STATE_DIM = 4
ACTION_DIM = 2

# --- 強化学習（DQN）ハイパーパラメータ ---
LEARNING_RATE = 0.001
GAMMA = 0.95
EPSILON_START = 1.0
EPSILON_END = 0.01
EPSILON_DECAY = 0.9995
MEMORY_SIZE = 10000
BATCH_SIZE = 64
MIN_GREEN_TIME = 10
TARGET_UPDATE_INTERVAL = 100 # target_netを更新する間隔 (ステップ数)

# --- 学習の全体設定 ---
TOTAL_EPISODES = 20       # ★ ご要望の 50 エピソードに設定
SIM_STEPS_PER_EPISODE = 3600 # 1エピソードあたりのステップ数 (1時間)


# --- 1. AIの「脳」となるニューラルネットワーク(DQN)を定義 ---
class DQN(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(DQN, self).__init__()
        self.layer1 = nn.Linear(state_dim, 128)
        self.layer2 = nn.Linear(128, 128)
        self.layer3 = nn.Linear(128, action_dim)

    def forward(self, x):
        x = F.relu(self.layer1(x))
        x = F.relu(self.layer2(x))
        return self.layer3(x)

# --- 2. 経験を保存する「リプレイバッファ」を定義 ---
class ReplayMemory:
    def __init__(self, capacity):
        self.memory = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state):
        self.memory.append((state, action, reward, next_state))

    def sample(self, batch_size):
        return random.sample(self.memory, batch_size)

    def __len__(self):
        return len(self.memory)

# --- 3. DQNエージェント本体 (観測・行動・学習) ---
class DQNAgent:
    def __init__(self, state_dim, action_dim):
        self.state_dim = state_dim
        self.action_dim = action_dim

        self.policy_net = DQN(state_dim, action_dim)
        self.target_net = DQN(state_dim, action_dim)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=LEARNING_RATE)
        self.loss_fn = nn.MSELoss()
        self.memory = ReplayMemory(MEMORY_SIZE)
        self.epsilon = EPSILON_START

    def get_state(self):
        """現在の状態を観測する (AIの「目」)"""
        state = []
        for direction, lane_ids in INCOMING_LANES.items():
            total_waiting_cars = 0
            for lane_id in lane_ids:
                total_waiting_cars += traci.lane.getLastStepHaltingNumber(lane_id)
            state.append(total_waiting_cars)
        return np.array(state, dtype=np.float32)

    def get_reward(self, state):
        """報酬を計算する (待ち台数の合計のマイナス値)"""
        return -np.sum(state)

    def select_action(self, state, do_learning=True):
        """ε-greedy法で行動を選択する"""
        # do_learningがFalse（評価時）の場合、必ず最適な行動をとる
        if not do_learning or random.random() > self.epsilon:
            # 活用 (Q値最大)
            with torch.no_grad():
                state_tensor = torch.tensor(state, dtype=torch.float32).unsqueeze(0)
                q_values = self.policy_net(state_tensor)
                return q_values.argmax().item()
        else:
            # 探索 (ランダム)
            return random.randint(0, self.action_dim - 1)

    def learn(self):
        """リプレイバッファから経験をサンプリングして学習"""
        if len(self.memory) < BATCH_SIZE:
            return None

        batch = self.memory.sample(BATCH_SIZE)
        states, actions, rewards, next_states = zip(*batch)

        state_batch = torch.tensor(np.array(states), dtype=torch.float32)
        action_batch = torch.tensor(actions, dtype=torch.int64).unsqueeze(1)
        reward_batch = torch.tensor(rewards, dtype=torch.float32)
        next_state_batch = torch.tensor(np.array(next_states), dtype=torch.float32)

        q_values = self.policy_net(state_batch).gather(1, action_batch)
        next_q_values = self.target_net(next_state_batch).max(1)[0].detach()
        expected_q_values = reward_batch + (GAMMA * next_q_values)

        loss = self.loss_fn(q_values, expected_q_values.unsqueeze(1))

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return loss.item()

    def update_target_net(self):
        """target_net の重みを policy_net の重みで上書きコピー"""
        self.target_net.load_state_dict(self.policy_net.state_dict())

    def update_epsilon(self):
        """ε（探索率）を減衰させる"""
        if self.epsilon > EPSILON_END:
            self.epsilon *= EPSILON_DECAY

# --- 1エピソード実行 ---
def run_episode(agent, episode_num, do_learning=True):
    """
    1エピソード分のシミュレーションを実行する
    do_learning=True: AIの学習と探索を行う
    do_learning=False: AIの学習を行わず、常に最適な行動をとり評価する
    """
    global sumo_cmd # メインで設定されたsumo_cmdを参照
    traci.start(sumo_cmd)

    step = 0
    total_reward = 0
    total_loss = 0
    steps_since_loss = 0

    if do_learning:
        print(f"--- エピソード {episode_num} (学習) 開始 (ε: {agent.epsilon:.4f}) ---")
    else:
        print(f"--- エピソード {episode_num} (評価) 開始 ---")


    # 最初の状態を観測
    current_state = agent.get_state()
    current_phase = traci.trafficlight.getPhase(TRAFFIC_LIGHT_ID)
    action_time = step
    last_action = 0

    while step < SIM_STEPS_PER_EPISODE:
        traci.simulationStep()

        if step >= action_time:
            # 1. AIが行動を選択
            action = agent.select_action(current_state, do_learning)
            last_action = action

            # 2. 選択した行動（フェーズ）を実行
            if action == 0: # 南北を緑
                new_phase = PHASE_NS_GREEN
            else: # 東西を緑
                new_phase = PHASE_EW_GREEN

            if current_phase != new_phase:
                traci.trafficlight.setPhase(TRAFFIC_LIGHT_ID, new_phase)
                current_phase = new_phase

            action_time = step + MIN_GREEN_TIME

        if step > 0:
            next_state = agent.get_state()
            reward = agent.get_reward(next_state)
            total_reward += reward

            # 4. 経験をリプレイバッファに保存 (学習時のみ)
            if do_learning:
                agent.memory.push(current_state, last_action, reward, next_state)

            current_state = next_state

        # 5. AIの脳を学習させる (学習時のみ)
        if do_learning and len(agent.memory) > BATCH_SIZE:
            loss = agent.learn()
            if loss is not None:
                total_loss += loss
                steps_since_loss += 1

        # 6. 定期的に target_net を更新 (学習時のみ)
        if do_learning and step % TARGET_UPDATE_INTERVAL == 0:
            agent.update_target_net()

        # 7. ε（探索率）を更新 (学習時のみ)
        if do_learning:
            agent.update_epsilon()

        step += 1

    traci.close()

    if steps_since_loss == 0:
        avg_loss = 0.0
    else:
        avg_loss = total_loss / steps_since_loss

    print(f"--- エピソード {episode_num} 終了 ---")
    print(f"  合計報酬: {total_reward:.2f}")
    if do_learning:
        print(f"  平均損失: {avg_loss:.4f}")

    return total_reward

# ★ 新しい関数: 比較対象（ベンチマーク）
def run_benchmark_episode():
    """
    比較対象（AIを使わないシンプルな感応式信号）を実行する
    """
    print("--- 比較ベンチマーク (感応式) 開始 ---")
    global sumo_cmd
    traci.start(sumo_cmd)

    step = 0
    total_reward = 0

    current_phase = traci.trafficlight.getPhase(TRAFFIC_LIGHT_ID)
    action_time = step

    # get_state と get_reward を使うためだけにDQNクラスのインスタンスを仮作成
    # (学習やモデルは一切使わない)
    temp_agent = DQNAgent(STATE_DIM, ACTION_DIM)

    while step < SIM_STEPS_PER_EPISODE:
        traci.simulationStep()

        if step >= action_time:
            # AIではなく、シンプルなロジックで行動を決定
            current_state = temp_agent.get_state()

            # 待機台数を比較 (南北 vs 東西)
            wait_ns = current_state[0] + current_state[1] # 北 + 南
            wait_ew = current_state[2] + current_state[3] # 東 + 西

            if wait_ns >= wait_ew:
                new_phase = PHASE_NS_GREEN
            else:
                new_phase = PHASE_EW_GREEN

            if current_phase != new_phase:
                traci.trafficlight.setPhase(TRAFFIC_LIGHT_ID, new_phase)
                current_phase = new_phase

            action_time = step + MIN_GREEN_TIME

        if step > 0:
            reward = temp_agent.get_reward(temp_agent.get_state())
            total_reward += reward

        step += 1

    traci.close()
    print(f"--- 比較ベンチマーク 終了 ---")
    print(f"  合計報酬: {total_reward:.2f}")
    return total_reward


# ★ 変更点: グラフ描画関数を、ベンチマーク結果も描画できるように変更
def plot_rewards(reward_history, benchmark_reward):
    """
    学習の進捗（報酬）とベンチマークをグラフに描画する
    """
    plt.figure(figsize=(12, 6))
    plt.plot(reward_history, label='DQN Agent (AI学習)', marker='o', markersize=4)

    # ベンチマーク結果を赤色の水平線で描画
    if benchmark_reward is not None:
        plt.axhline(y=benchmark_reward, color='r', linestyle='--', label=f'比較: 感応式信号 (報酬: {benchmark_reward:.2f})')

    plt.title('Learning Curve: Total Reward per Episode')
    plt.xlabel('Episode (エピソード回数)')
    # ★ 修正点: Y軸のラベルを修正 (マイナスが減る＝高いほうが良い)
    plt.ylabel('Total Reward (高いほど良い)')
    plt.legend() # 凡例を表示
    plt.grid(True)
    plt.savefig("learning_curve.png") # グラフを画像ファイルとして保存
    print("学習曲線グラフを 'learning_curve.png' として保存しました。")
    # plt.show() # Jupyternotebookなどではこちらを使う

# ★ 変更点: メイン実行部分でベンチマークを先に実行
if __name__ == "__main__":

    if 'matplotlib' not in sys.modules:
        print("警告: matplotlib がインストールされていません。")
        print("グラフを描画するには、ターミナルで pip install matplotlib を実行してください。")

    # --- 1. 比較ベンチマークの実行 (GUIなしで実行) ---
    if use_gui:
        sumo_binary_gui = os.path.join(os.environ['SUMO_HOME'], 'bin', 'sumo-gui.exe')
    sumo_binary_nogui = os.path.join(os.environ['SUMO_HOME'], 'bin', 'sumo.exe')

    # ベンチマーク実行のため、一時的にGUIなしのコマンドを設定
    sumo_cmd = [sumo_binary_nogui, "-c", "cross.sumocfg"]
    benchmark_reward = run_benchmark_episode()

    # --- 2. DQNエージェントの学習 ---
    # メインの学習用に、設定 (use_gui) に基づいたコマンドを再設定
    if use_gui:
        sumo_cmd = [sumo_binary_gui, "-c", "cross.sumocfg"]
    else:
        sumo_cmd = [sumo_binary_nogui, "-c", "cross.sumocfg"]

    agent = DQNAgent(STATE_DIM, ACTION_DIM)
    reward_history = []

    start_time = time.time()
    print(f"--- {TOTAL_EPISODES} エピソードの学習を開始します ---")

    for i in range(TOTAL_EPISODES):
        # 1エピソード実行し、合計報酬を受け取る (do_learning=True)
        total_reward = run_episode(agent, i, do_learning=True)
        reward_history.append(total_reward)

    end_time = time.time()
    print(f"--- 全 {TOTAL_EPISODES} エピソードの学習が完了しました ---")
    print(f"  学習にかかった総時間: {(end_time - start_time):.2f} 秒")

    # --- 3. 結果の保存と描画 ---
    model_save_path = "dqn_model.pth"
    torch.save(agent.policy_net.state_dict(), model_save_path)
    print(f"学習済みモデルを '{model_save_path}' として保存しました。")

    if 'matplotlib' in sys.modules:
        plot_rewards(reward_history, benchmark_reward) # ベンチマーク結果を渡す

