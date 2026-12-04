# QCRL
QCRL forms a closed execution--learning loop. The variational quantum Actor--Critic provides nonlinear policy and value representations; the constraint manifold supplies immediate action-level correction; and constrained policy optimization progressively incorporates safety into the learned policy. In contrast to quantum RL methods that mainly improve representation or optimization, QCRL explicitly couples quantum policy learning with physical safety constraints at both execution and training time. We evaluate these complementary roles in Webots using obstacle-free and obstacle-present navigation scenarios, which respectively emphasize cooperative policy learning and safety-aware collision avoidance. This design allows the experiments to assess not only whether the quantum policy learns the cooperative task, but also whether the additional safety mechanisms preserve task performance while reducing unsafe interactions.


## Task Scenarios
We used six e-puck robots to evaluate the QCRL method in a 2*2 Webots environment. We conducted training in both an obstacle-free scenario and a scenario with obstacles. The main focus was on collaborative learning without static obstacles, while in the scenario with obstacles, four obstacles were introduced to further assess safety and collision avoidance capabilities. Each method was trained for 500 rounds, with each round involving a maximum of 800 steps of interaction.



## 📁 Directory Structure

```text
QCRL/
├── atacom/
│   └── navigation_manifold.py
├── config.py
├── requirements.txt
├── controllers/
│   ├── epuck_controller/
│   │   └── epuck_controller.py
│   └── supervisor_controller_navigation/
│       ├── AC/
│       │   ├── __init__.py
│       │   ├── model.py
│       │   └── quantum_policy.py
│       ├── base_runner.py
│       ├── main.py
│       ├── my_runner.py
│       ├── supervisor_controller_navigation.py
│       └── utilities.py
└── worlds/
    ├── E-puck.proto
    ├── generated_world.wbt
    ├── generate_wbt.py
    └── worlds.wbt
```


## Included Environments

1. obstacle-free scenarios
<img width="692" height="487" alt="image" src="https://github.com/user-attachments/assets/d461dd25-438e-43a6-b807-2922a7c61d60" />



2. obstacle scenarios
<img width="621" height="485" alt="image" src="https://github.com/user-attachments/assets/48daf3db-045c-44bc-9e12-bba32359635a" />



## Environment Setup

### 1. Webots

The simulator is built on Webots 2023b. Grab the build compatible with your OS from the [official releases page](https://github.com/cyberbotics/webots/releases) and install it.

### 2. Anaconda / Miniconda

Use Anaconda or Miniconda to manage the Python environment. Install either one from the [Anaconda](https://www.anaconda.com/download) or [Miniconda](https://docs.conda.io/en/latest/miniconda.html) official website.

### 3. Configure Python Virtual Environment

This project is configured on Ubuntu 20.04 with Python 3.8.20. 

Install dependencies with pip using requirements.txt

```text
# Create and activate environment
conda create -n ql python=3.8.20 -y
conda activate ql

# Install dependencies
pip install -r requirements.txt
```


## Start

### 1. Clone this Repository

```text
git clone https://github.com/SICC-Group/QCRL.git
cd QCRL
```

### 2. Generate Simulation World Files

The worlds/ directory already contains the pre-generated generated_world.wbt scene file. Please open Webots in the ql environment and then load the corresponding environment.

```text
conda activate ql
webots
```

### 3. Start training

Please load the corresponding conda environment named "ql" first. Enter the corresponding execution directory and then start the training process.

```text
conda activate ql
cd cooperative-navigation-rl/controllers/supervisor_controller_navigation
python main.py
```

#### individual state | 全局状态
`num_agent` * (2`pos` + 1`rotation`) + `num_target` * (2`pos`)


#### action | 动作
每个智能体动作为二维连续向量：`[left_wheel_ratio, right_wheel_ratio]`。

- 取值范围：`[-1, 1]`
- 执行方式：左右轮速度分别为 `max_speed * left_wheel_ratio` 与 `max_speed * right_wheel_ratio`
- 默认启用 **约束流形安全层**：先将动作映射为平面速度，再基于不等式约束 `g(q)<=0` 的 slack 等式化、雅可比与切空间投影进行纠偏，最终发送安全动作到轮子控制器。

#### constraint manifold safety | 约束流形安全层
- 主要约束：边界安全距离、智能体间最小间距（用于降低碰撞）。
- 离散时间纠偏：包含一步预测误差纠偏项，适配 Webots 离散步进。
- 关键参数（`config.py`）：
  - `--use_constraint_manifold`（默认启用）
  - `--manifold_kc`
  - `--manifold_heading_gain`
  - `--manifold_safety_margin`
  - `--manifold_wheel_radius`
  - `--manifold_axle_length`

#### Reward Structure
- Distance reward, coefficient: -1

    - Calculate the distance from each agent to the nearest target, and normalize it relative to the initial nearest distance into the range [0, 1]. The farther the distance, the larger the penalty (multiplied by -1).

    - If the current distance is smaller than the historical distance, give a +1 reward.

    - Alive-agent mask: compute the reward only for alive agents.

- Collision penalty, coefficient: -10

    - Determine whether the infrared sensor value is greater than the threshold; if so, record it as the presence of an obstacle.

- Capture reward, coefficient: 50

    - After capture, the agent dies.


### Experimental results


