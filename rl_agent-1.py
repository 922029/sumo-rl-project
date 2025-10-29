import os
import sys
import traci # SUMOとPythonを連携させるためのライブラリ
import time # 時間制御のためのライブラリ（デバッグ用）

# SUMOの環境変数が設定されているか確認
# ... 既存のコード ...
if 'SUMO_HOME' in os.environ:
    tools = os.path.join(os.environ['SUMO_HOME'], 'tools')
    sys.path.append(tools)
else:
    sys.exit("please declare environment variable 'SUMO_HOME'")

# --- ここからがメインプログラム ---

# 実行するSUMOの設定ファイル
# ... 既存のコード ...
use_gui = True
if use_gui:
    sumo_binary = os.path.join(os.environ['SUMO_HOME'], 'bin', 'sumo-gui.exe') # Windowsの場合
    # sumo_binary = os.path.join(os.environ['SUMO_HOME'], 'bin', 'sumo-gui') # Mac/Linuxの場合
else:
    sumo_binary = os.path.join(os.environ['SUMO_HOME'], 'bin', 'sumo.exe') # Windowsの場合
    # sumo_binary = os.path.join(os.environ['SUMO_HOME'], 'bin', 'sumo') # Mac/Linuxの場合

sumo_cmd = [sumo_binary, "-c", "cross.sumocfg"]

# --- AIのための設定 ---

# 信号機のID（cross.nod.xmlで定義したもの）
TRAFFIC_LIGHT_ID = "center"

# 信号機のフェーズ（cross.net.xmlの<tlLogic>で定義される順番）
# SUMOはnetconvert時に信号のロジックを自動生成します。
# 0: 南北方向が緑, 1: 南北方向が黄
# 2: 東西方向が緑, 3: 東西方向が黄
PHASE_NS_GREEN = 0  # North-South Green (南北 緑)
PHASE_EW_GREEN = 2  # East-West Green (東西 緑)

# 観測対象のレーン（道路）ID
# (cross.edg.xmlで定義したID + レーン番号 _0, _1, _2)
INCOMING_LANES = {
    "north": ["N_to_C_0", "N_to_C_1", "N_to_C_2"],
    "south": ["S_to_C_0", "S_to_C_1", "S_to_C_2"],
    "east":  ["E_to_C_0", "E_to_C_1", "E_to_C_2"],
    "west":  ["W_to_C_0", "W_to_C_1", "W_to_C_2"],
}

def get_state():
    """
    現在の状態を観測する関数 (AIの「目」)
    各流入方向（北、南、東、西）のトータルの待ち車両数を返す
    """
    state = {}
    for direction, lane_ids in INCOMING_LANES.items():
        # 各方向の3レーンの待ち台数を合計する
        total_waiting_cars = 0
        for lane_id in lane_ids:
            # traci.lane.getLastStepHaltingNumber: そのレーンで停止している（速度が0.1m/s未満）車両数を返す
            total_waiting_cars += traci.lane.getLastStepHaltingNumber(lane_id)
        state[direction] = total_waiting_cars

    return state

def select_action_simple_logic(current_state):
    """
    観測した状態に基づき、AIが行動を決定する（単純なロジック版）
    （強化学習AIに置き換える前の、基本的な感応式信号のロジック）
    """
    # 1. 垂直方向（南北）の待ち台数を合計
    wait_ns = current_state["north"] + current_state["south"]

    # 2. 水平方向（東西）の待ち台数を合計
    wait_ew = current_state["east"] + current_state["west"]

    # 3. 待ち台数が多い方を「緑」にする
    if wait_ns > wait_ew:
        # 南北方向の待ちが多い -> 南北を緑にする
        return PHASE_NS_GREEN
    else:
        # 東西方向の待ちが多い（または同じ） -> 東西を緑にする
        return PHASE_EW_GREEN

def run_simulation():
    """
    シミュレーションを実行するメイン関数
    """
    # Traciを通じてSUMOを起動
    traci.start(sumo_cmd)

    step = 0

    # AIが次に行動するまでの待機時間（例：10秒ごとに行動決定）
    ACTION_INTERVAL = 10
    next_action_time = 0

    # 3600ステップ（3600秒 = 1時間）シミュレーションが続く
    while step < 3600:
        # シミュレーションを1ステップ進める
        traci.simulationStep()

        # 現在のシミュレーション時刻が、次の行動決定時刻を過ぎたか？
        if step >= next_action_time:

            # --- ここからがAIのロジック ---

            # 1. 現在の状態を観測する
            current_state = get_state()
            print(f"ステップ {step}: 観測状態 (待ち台数) = {current_state}")

            # 2. 観測した状態に基づき、AIが行動を決定する
            action = select_action_simple_logic(current_state)

            # 3. 決定した行動（信号フェーズ）を実行する
            # ただし、現在のフェーズと違う場合のみ実行（黄信号を挟むため）
            current_phase = traci.trafficlight.getPhase(TRAFFIC_LIGHT_ID)

            if action != current_phase:
                print(f"  -> 行動実行: 信号をフェーズ {action} に変更します。")
                # setPhase: 指定したフェーズに（黄信号などを経由して）切り替える
                traci.trafficlight.setPhase(TRAFFIC_LIGHT_ID, action)
            else:
                print(f"  -> 行動維持: 現在のフェーズ {action} を維持します。")

            # 4. 次の行動決定時刻を更新する (10秒後)
            next_action_time = step + ACTION_INTERVAL

            # 5. 報酬の計算と学習 (ここはまだ実装しない)
            # ------------------------------------

        step += 1

    # シミュレーション終了
    traci.close()
    print("Simulation finished.")

# --- メイン関数の実行 ---
if __name__ == "__main__":
    run_simulation()

