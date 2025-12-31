import serial
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import time
import os
from datetime import datetime
import threading
import queue
import platform

# 设置中文字体
def set_chinese_font():
    system = platform.system()
    if system == 'Windows':
        plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
    elif system == 'Darwin':
        plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'Heiti TC', 'DejaVu Sans']
    else:
        plt.rcParams['font.sans-serif'] = ['WenQuanYi Micro Hei', 'DejaVu Sans']
    
    plt.rcParams['axes.unicode_minus'] = False
    plt.rcParams['font.size'] = 10

# 应用字体设置
set_chinese_font()

class DualChannelEMGCollector:
    def __init__(self, port='COM7', baudrate=9600, window_size=1000):
        self.serial_port = port
        self.baudrate = baudrate
        self.ser = None
        self.data_queue = queue.Queue()
        self.is_running = False
        self.collection_mode = 'r'  # r: 实时, t: 10秒采集
        self.current_label = "raw_data" # 当前采集动作的标签
        self.window_size = window_size
        self.channel1_buffer = []  # 通道1数据缓冲区
        self.channel2_buffer = []  # 通道2数据缓冲区
        self.start_time = 0
        
        # 创建图形界面
        self.fig = plt.figure(figsize=(14, 10))
        gs = plt.GridSpec(3, 2, figure=self.fig, height_ratios=[1, 1, 0.4], hspace=0.3, wspace=0.3)
        
        # 通道1信号图
        self.ax1 = self.fig.add_subplot(gs[0, :])
        self.channel1_line, = self.ax1.plot([], [], 'b-', alpha=0.8, label='左脸 (A0)')
        self.ax1.set_ylim(0, 1024)
        self.ax1.set_title('通道1 - 实时EMG信号', fontsize=12)
        self.ax1.grid(True, alpha=0.3)
        
        # 通道2信号图
        self.ax2 = self.fig.add_subplot(gs[1, :])
        self.channel2_line, = self.ax2.plot([], [], 'r-', alpha=0.8, label='右脸 (A1)')
        self.ax2.set_ylim(0, 1024)
        self.ax2.set_title('通道2 - 实时EMG信号', fontsize=12)
        self.ax2.grid(True, alpha=0.3)
        
        # 状态显示区域
        self.ax3 = self.fig.add_subplot(gs[2, 0])
        self.ax3.axis('off')
        self.status_text = self.ax3.text(0.5, 0.5, '等待指令...', 
                                        ha='center', va='center', fontsize=12, color='darkblue',
                                        transform=self.ax3.transAxes)
        
        # 操作说明区域 - 已更新自动命名说明
        self.ax4 = self.fig.add_subplot(gs[2, 1])
        self.ax4.axis('off')
        instruction_text = (
            '【自动命名采集 - 10秒】\n'
            '按 1: 正常状态 (normal_rest)\n'
            '按 2: 正常笑容 (smile_happy)\n'
            '按 3: 左侧偏瘫 (left_paralysis)\n'
            '按 4: 右侧偏瘫 (right_paralysis)\n'
            '--------------------------\n'
            'r: 恢复实时模式 | q: 退出程序'
        )
        self.ax4.text(0.1, 0.5, instruction_text, 
                      ha='left', va='center', fontsize=10,
                      transform=self.ax4.transAxes,
                      bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        
        self.fig.suptitle('双通道EMG自动数据采集系统', fontsize=14, y=0.97)
        self.stats_text = self.fig.text(0.02, 0.98, '', ha='left', va='top', fontsize=9,
                                       bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.7))
        plt.tight_layout()

    def connect_serial(self):
        try:
            self.ser = serial.Serial(self.serial_port, self.baudrate, timeout=1)
            print(f"已连接到串口 {self.serial_port}")
            return True
        except Exception:
            import serial.tools.list_ports
            ports = list(serial.tools.list_ports.comports())
            for port in ports:
                try:
                    self.ser = serial.Serial(port.device, self.baudrate, timeout=1)
                    print(f"自动连接到串口: {port.device}")
                    return True
                except: continue
            return False

    def read_serial_data(self):
        while self.is_running:
            if self.ser and self.ser.in_waiting > 0:
                try:
                    line = self.ser.readline().decode('utf-8').strip()
                    if ',' in line:
                        values = line.split(',')
                        if len(values) == 2:
                            self.data_queue.put((int(values[0]), int(values[1])))
                except: continue

    def save_data(self, ch1_data, ch2_data, prefix):
        if not os.path.exists('collected_data'):
            os.makedirs('collected_data')
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"collected_data/{prefix}_{timestamp}.txt"
        with open(filename, 'w') as f:
            for i in range(min(len(ch1_data), len(ch2_data))):
                f.write(f"{ch1_data[i]},{ch2_data[i]}\n")
        return filename

    def update_plot(self, frame):
        try:
            while not self.data_queue.empty():
                ch1, ch2 = self.data_queue.get()
                self.channel1_buffer.append(ch1)
                self.channel2_buffer.append(ch2)
            
            # 限制实时显示的窗口大小
            if len(self.channel1_buffer) > self.window_size:
                disp_ch1 = self.channel1_buffer[-self.window_size:]
                disp_ch2 = self.channel2_buffer[-self.window_size:]
            else:
                disp_ch1 = self.channel1_buffer
                disp_ch2 = self.channel2_buffer

            x_data = range(len(disp_ch1))
            self.channel1_line.set_data(x_data, disp_ch1)
            self.ax1.set_xlim(0, max(len(disp_ch1), 100))
            self.channel2_line.set_data(x_data, disp_ch2)
            self.ax2.set_xlim(0, max(len(disp_ch2), 100))

            # 采集模式下的计时逻辑
            if self.collection_mode == 't':
                elapsed = time.time() - self.start_time
                if elapsed >= 10:
                    fname = self.save_data(self.channel1_buffer, self.channel2_buffer, self.current_label)
                    self.collection_mode = 'r'
                    self.status_text.set_text(f"保存成功!\n{os.path.basename(fname)}")
                    print(f"已保存: {fname}")
                else:
                    self.status_text.set_text(f"正在采集 [{self.current_label}]\n剩余时间: {10-elapsed:.1f}s")
            
            return self.channel1_line, self.channel2_line
        except: return self.channel1_line, self.channel2_line

    def on_key_press(self, event):
        # 键位映射，确保文件名包含 2.py 识别所需的关键字
        label_map = {
            '1': 'normal_rest',
            '2': 'smile_happy',
            '3': 'left_paralysis',
            '4': 'right_paralysis'
        }
        
        if event.key in label_map:
            self.current_label = label_map[event.key]
            self.collection_mode = 't'
            self.start_time = time.time()
            self.channel1_buffer = [] # 清空缓冲区以开始新采集
            self.channel2_buffer = []
            print(f"开始采集 {self.current_label} 动作数据...")
        elif event.key == 'r':
            self.collection_mode = 'r'
            self.status_text.set_text("实时监视模式")
        elif event.key == 'q':
            self.is_running = False
            plt.close()

    def run(self):
        if not self.connect_serial():
            print("错误: 无法找到 Arduino 串口！")
            return
        self.is_running = True
        self.serial_thread = threading.Thread(target=self.read_serial_data, daemon=True)
        self.serial_thread.start()
        self.fig.canvas.mpl_connect('key_press_event', self.on_key_press)
        ani = animation.FuncAnimation(self.fig, self.update_plot, interval=50, cache_frame_data=False)
        plt.show()

if __name__ == "__main__":
    collector = DualChannelEMGCollector(port='COM7') # 请根据实际修改端口
    collector.run()