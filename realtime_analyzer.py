import serial
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import time
import threading
import queue
import joblib
from datetime import datetime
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

set_chinese_font()

class DualChannelRealTimeAnalyzer:
    def __init__(self, model_path='dual_channel_facial_classifier.pkl', 
                 port='COM7', baudrate=9600):
        self.serial_port = port
        self.baudrate = baudrate
        self.ser = None
        self.is_running = False
        self.data_queue = queue.Queue()
        
        # 数据缓冲区
        self.channel1_buffer = [] # 右侧
        self.channel2_buffer = [] # 左侧
        
        # 加载模型并同步训练时的窗口大小
        try:
            saved_data = joblib.load(model_path)
            self.model = saved_data['model']
            self.scaler = saved_data['scaler']
            self.window_size = saved_data.get('window_size', 300) # 自动匹配2.py的窗口大小
            print(f"成功加载模型 (准确率: {saved_data.get('accuracy', 0):.2%})")
            print(f"同步窗口大小: {self.window_size}")
        except Exception as e:
            print(f"模型加载失败: {e}")
            self.model = None
            self.window_size = 300
        
        # 创建图形界面
        self.fig, ((self.ax1, self.ax2), (self.ax3, self.ax4)) = plt.subplots(2, 2, figsize=(15, 10))
        
        # 通道1 - 右侧
        self.channel1_line, = self.ax1.plot([], [], 'r-', alpha=0.7, label='右侧 (A0)')
        self.ax1.set_xlim(0, self.window_size)
        self.ax1.set_ylim(0, 1024)
        self.ax1.set_title('通道1 - 右侧实时信号 (A0)')
        self.ax1.grid(True, alpha=0.3)
        self.ax1.legend(loc='upper right')
        
        # 通道2 - 左侧
        self.channel2_line, = self.ax2.plot([], [], 'b-', alpha=0.7, label='左侧 (A1)')
        self.ax2.set_xlim(0, self.window_size)
        self.ax2.set_ylim(0, 1024)
        self.ax2.set_title('通道2 - 左侧实时信号 (A1)')
        self.ax2.grid(True, alpha=0.3)
        self.ax2.legend(loc='upper right')
        
        # 识别结果显示
        self.status_text = self.ax3.text(0.5, 0.5, '等待数据...', 
                                        ha='center', va='center', fontsize=18,
                                        transform=self.ax3.transAxes,
                                        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        self.ax3.axis('off')
        self.ax3.set_title('面部状态实时识别')
        
        # 特征详情显示
        self.feature_text = self.ax4.text(0.05, 0.95, '', 
                                         ha='left', va='top', fontsize=11,
                                         transform=self.ax4.transAxes, fontfamily='monospace')
        self.ax4.axis('off')
        self.ax4.set_title('实时特征参数 (22维)')
        
        self.fig.tight_layout(rect=[0, 0.03, 1, 0.95])
        self.fig.suptitle('双通道面部状态实时分析系统 (1:右 A0 / 2:左 A1)', fontsize=16)
        
        self.last_prediction_time = 0
        self.prediction_interval = 0.1 # 每0.1秒预测一次

    def extract_single_channel_features(self, data):
        """提取9个时域增强特征，必须与2.py一致"""
        if len(data) < 10: return np.zeros(9)
        
        data_array = np.array(data)
        data_centered = data_array - np.mean(data_array) # 中心化以计算ZC
        
        rms = np.sqrt(np.mean(np.square(data_array)))
        mean = np.mean(data_array)
        std = np.std(data_array)
        max_val = np.max(data_array)
        min_val = np.min(data_array)
        variance = np.var(data_array)
        energy = np.sum(np.square(data_array))
        
        # 增强特征
        zc = np.sum(np.diff(np.sign(data_centered)) != 0) / len(data_centered)
        wl = np.sum(np.abs(np.diff(data_array)))
        
        return [rms, mean, std, max_val, min_val, variance, energy, zc, wl]

    def extract_dual_channel_features(self, ch1_data, ch2_data):
        """合成22个特征向量"""
        ch1_f = self.extract_single_channel_features(ch1_data)
        ch2_f = self.extract_single_channel_features(ch2_data)
        
        min_len = min(len(ch1_data), len(ch2_data))
        ch1_a = np.array(ch1_data[:min_len])
        ch2_a = np.array(ch2_data[:min_len])
        
        # 相关性与比例特征
        corr = np.corrcoef(ch1_a, ch2_a)[0, 1] if min_len > 1 else 0
        if np.isnan(corr): corr = 0
        
        rms_ratio = ch1_f[0] / ch2_f[0] if ch2_f[0] != 0 else 0
        mean_diff = ch1_f[1] - ch2_f[1] # 右侧 - 左侧
        std_ratio = ch1_f[2] / ch2_f[2] if ch2_f[2] != 0 else 0
        
        return np.concatenate([ch1_f, ch2_f, [corr, rms_ratio, mean_diff, std_ratio]])

    def update_display(self, frame):
        # 处理新收到的串口数据
        while not self.data_queue.empty():
            ch1_val, ch2_val = self.data_queue.get()
            self.channel1_buffer.append(ch1_val)
            self.channel2_buffer.append(ch2_val)
        
        # 维护缓冲区长度
        if len(self.channel1_buffer) > self.window_size:
            self.channel1_buffer = self.channel1_buffer[-self.window_size:]
            self.channel2_buffer = self.channel2_buffer[-self.window_size:]
        
        if not self.channel1_buffer: return self.channel1_line, self.channel2_line

        # 更新波形图
        x_axis = range(len(self.channel1_buffer))
        self.channel1_line.set_data(x_axis, self.channel1_buffer)
        self.channel2_line.set_data(x_axis, self.channel2_buffer)
        
        # 实时预测逻辑
        current_time = time.time()
        if (current_time - self.last_prediction_time >= self.prediction_interval and 
            len(self.channel1_buffer) >= self.window_size and self.model is not None):
            
            # 提取22维特征并标准化
            features = self.extract_dual_channel_features(self.channel1_buffer, self.channel2_buffer)
            features_scaled = self.scaler.transform([features])
            
            # 获取预测概率
            probs = self.model.predict_proba(features_scaled)[0]
            pred_idx = np.argmax(probs)
            confidence = probs[pred_idx]
            
            state_mapping = {0: "正常状态", 1: "正常笑容", 2: "左侧偏瘫", 3: "右侧偏瘫"}
            current_state = state_mapping.get(pred_idx, "未知")
            
            # 更新UI文本
            color = 'green' if pred_idx < 2 else 'red'
            self.status_text.set_text(f"检测结果: {current_state}\n置信度: {confidence:.1%}")
            self.status_text.set_bbox(dict(facecolor=color, alpha=0.3))
            
            f_display = (
                f"右侧(Ch1) RMS: {features[0]:.2f}\n"
                f"左侧(Ch2) RMS: {features[9]:.2f}\n"
                f"相关系数: {features[18]:.3f}\n"
                f"均值差(右-左): {features[20]:.2f}\n"
                f"波形长度(右): {features[8]:.0f}"
            )
            self.feature_text.set_text(f_display)
            self.last_prediction_time = current_time
            
        return self.channel1_line, self.channel2_line, self.status_text

    def read_serial_data(self):
        """后台线程读取串口"""
        while self.is_running and self.ser:
            if self.ser.in_waiting > 0:
                try:
                    line = self.ser.readline().decode('utf-8').strip()
                    if ',' in line:
                        vals = line.split(',')
                        if len(vals) == 2:
                            self.data_queue.put((int(vals[0]), int(vals[1])))
                except: continue

    def run(self):
        try:
            self.ser = serial.Serial(self.serial_port, self.baudrate, timeout=1)
            print(f"已连接到 {self.serial_port}，开始分析...")
            self.is_running = True
            threading.Thread(target=self.read_serial_data, daemon=True).start()
            
            # 启动动画渲染
            ani = animation.FuncAnimation(self.fig, self.update_display, 
                                        interval=50, blit=True, cache_frame_data=False)
            plt.show()
        except Exception as e:
            print(f"运行失败: {e}")
        finally:
            self.is_running = False
            if self.ser: self.ser.close()

if __name__ == "__main__":
    # 请确保此时COM7未被Arduino监视器占用
    analyzer = DualChannelRealTimeAnalyzer(port='COM7')
    analyzer.run()