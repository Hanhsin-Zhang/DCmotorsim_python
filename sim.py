import os
import yaml
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

# ==========================================
# 1. 生成示例 YAML 配置文件 (方便直接运行测试)
# ==========================================
def create_sample_yaml(filename="motor_config.yaml"):
    config_data = {
        "Motor": {
            "U": 9.0,           # 输入阶跃电压 (V)
            "R": 1.58,            # 终端电阻 (Ohm)
            "L": 0.00578,        # 相电感 (H)
            "Kt": 0.0048,         # 转矩常数 (Nm/A)
            "Ke": 0.0057,         # 反电动势常数 (V/(rad/s)) (国际单位下约等于Kt)
            "Jm": 0.000001,         # 电机转子转动惯量 (kg*m^2)
            "Bm": 8.53e-07         # 电机内部黏滞摩擦系数 (Nm*s/rad)
        },
        "Transmission": {
            "N": 100.0,           # 减速箱减速比 (电机转速:输出转速)
            "eta": 0.6,          # 传动效率 (0~1)
            "Jg": 0.001         # 减速箱折算到输入端的等效惯量 (kg*m^2)
        },
        "Load": {
            "JL": 0.05,          # 负载转动惯量 (kg*m^2)
            "TL": 0.5,           # 恒定负载阻力矩 (Nm) - 比如重力提升负载
            "BL": 0.01           # 负载黏滞摩擦系数 (Nm*s/rad)
        },
        "Simulation": {
            "t_end": 1.5,        # 模拟总时长 (s)
            "max_step": 0.001    # 最大仿真步长 (s)
        }
    }
    with open(filename, 'w', encoding='utf-8') as f:
        yaml.dump(config_data, f, default_flow_style=False, allow_unicode=True)
    print(f"已生成示例配置文件: {filename}")

# ==========================================
# 2. 从 YAML 文件加载参数
# ==========================================
def load_config(filename="motor_config.yaml"):
    with open(filename, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    return config

# ==========================================
# 3. 定义电机系统的微分方程 (核心物理模型)
# ==========================================
def motor_dynamics(t, y, params):
    """
    状态变量 y = [i, omega_m, theta_m]
    i: 电机电流 (A)
    omega_m: 电机角速度 (rad/s)
    theta_m: 电机转角 (rad)
    """
    i, omega_m, theta_m = y
    
    # 解析折算后的等效参数
    U = params['U']
    R, L, Kt, Ke = params['R'], params['L'], params['Kt'], params['Ke']
    J_eq = params['J_eq']
    B_eq = params['B_eq']
    T_eq_load = params['T_eq_load']

    # 1. 电气方程 (di/dt)
    di_dt = (U - i * R - Ke * omega_m) / L
    
    # 2. 机械方程 (d(omega_m)/dt)
    # 计算电磁扭矩
    Tm = Kt * i
    # 为了防止启动前负载扭矩导致电机反转（假设系统有自锁或只能单向启动），加入简单判断
    net_torque = Tm - T_eq_load - B_eq * omega_m
    if omega_m <= 0 and net_torque < 0:
        # 如果还没转起来且电磁力矩不足以克服负载，则加速度为0 (处于堵转/启动阶段)
        domega_dt = 0
    else:
        domega_dt = net_torque / J_eq
        
    # 3. 运动学方程 (d(theta_m)/dt)
    dtheta_dt = omega_m
    
    return [di_dt, domega_dt, dtheta_dt]

# ==========================================
# 4. 主程序：执行仿真与可视化
# ==========================================
def main():
    yaml_file = "motor_config.yaml"
    if not os.path.exists(yaml_file):
        create_sample_yaml(yaml_file)
        
    config = load_config(yaml_file)
    
    # 提取并计算折算到电机轴的等效参数
    m = config['Motor']
    trans = config['Transmission']
    ld = config['Load']
    sim = config['Simulation']
    
    params = {
        'U': m['U'], 'R': m['R'], 'L': m['L'], 'Kt': m['Kt'], 'Ke': m['Ke'],
        # 等效惯量 = 电机惯量 + 减速箱惯量 + 负载惯量 / N^2
        'J_eq': m['Jm'] + trans['Jg'] + ld['JL'] / (trans['N'] ** 2),
        # 等效黏滞摩擦 = 电机摩擦 + 负载摩擦 / N^2
        'B_eq': m['Bm'] + ld['BL'] / (trans['N'] ** 2),
        # 等效负载恒定扭矩 = 负载扭矩 / (N * 效率)
        'T_eq_load': ld['TL'] / (trans['N'] * trans['eta'])
    }
    
    print("----- 系统等效参数 (折算至电机转子侧) -----")
    print(f"等效惯量 J_eq: {params['J_eq']:.6f} kg*m^2")
    print(f"等效阻尼 B_eq: {params['B_eq']:.6f} Nm*s/rad")
    print(f"等效恒定负载扭矩 T_eq_load: {params['T_eq_load']:.6f} Nm")
    
    # 初始状态: [电流=0, 电机角速度=0, 电机转角=0]
    y0 =[0.0, 0.0, 0.0]
    t_span = (0, sim['t_end'])
    t_eval = np.linspace(0, sim['t_end'], int(sim['t_end']/sim['max_step']))
    
    # 运行常微分方程求解器 (Runge-Kutta 45)
    print("开始逐步物理模拟积分...")
    sol = solve_ivp(
        fun=lambda t, y: motor_dynamics(t, y, params),
        t_span=t_span,
        y0=y0,
        t_eval=t_eval,
        method='RK45'
    )
    
    t = sol.t
    current = sol.y[0]
    omega_motor = sol.y[1]
    theta_motor = sol.y[2]
    
    # 计算减速箱输出端的数据
    N = trans['N']
    omega_out_rpm = (omega_motor / N) * (30 / np.pi)  # 转换为 RPM
    theta_out_deg = np.degrees(theta_motor / N)       # 转换为 角度 (Degree)
    
    # ==========================================
    # 5. 可视化绘图
    # ==========================================
    plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
    plt.rcParams['axes.unicode_minus'] = False    # 用来正常显示负号
    
    fig, axs = plt.subplots(3, 1, figsize=(10, 10), sharex=True)
    fig.suptitle('全功率启动下直流电机系统瞬态物理模拟 (阶跃电压响应)', fontsize=16)
    
    # 1. 绘制电流曲线
    axs[0].plot(t, current, color='red', linewidth=2)
    axs[0].set_ylabel('电机相电流 (A)', fontsize=12)
    axs[0].grid(True, linestyle='--')
    axs[0].set_title('电流-时间响应 (注: 启动瞬间存在大电流冲击)', loc='left')
    
    # 2. 绘制转速曲线
    axs[1].plot(t, omega_out_rpm, color='blue', linewidth=2)
    axs[1].set_ylabel('输出端转速 (RPM)', fontsize=12)
    axs[1].grid(True, linestyle='--')
    axs[1].set_title('系统输出轴转速-时间关系', loc='left')
    
    # 3. 绘制转角曲线
    axs[2].plot(t, theta_out_deg, color='green', linewidth=2)
    axs[2].set_xlabel('时间 (s)', fontsize=12)
    axs[2].set_ylabel('输出端转角 (Degree°)', fontsize=12)
    axs[2].grid(True, linestyle='--')
    axs[2].set_title('系统输出轴转角-时间关系', loc='left')
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()