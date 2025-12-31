import numpy as np
import pandas as pd
import os
import glob
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, accuracy_score
import joblib
import warnings
warnings.filterwarnings('ignore')

class DualChannelFacialClassifier:
    def __init__(self, window_size=300): # 窗口大小设为300，增加样本密度
        self.window_size = window_size
        self.model = None
        self.scaler = StandardScaler()
        # 22个特征名：9个单通道特征 * 2 + 4个双通道关联特征
        self.feature_names = [
            'ch1_rms', 'ch1_mean', 'ch1_std', 'ch1_max', 'ch1_min', 'ch1_var', 'ch1_energy', 'ch1_zc', 'ch1_wl',
            'ch2_rms', 'ch2_mean', 'ch2_std', 'ch2_max', 'ch2_min', 'ch2_var', 'ch2_energy', 'ch2_zc', 'ch2_wl',
            'correlation', 'rms_ratio', 'mean_diff', 'std_ratio'
        ]
    
    def extract_single_channel_features(self, data):
        """从单通道数据中提取9个特征"""
        if len(data) < 10:
            return np.zeros(9)
        
        data_array = np.array(data)
        # 中心化处理用于计算过零率
        data_centered = data_array - np.mean(data_array)
        
        # 基础统计特征
        rms = np.sqrt(np.mean(np.square(data_array)))
        mean = np.mean(data_array)
        std = np.std(data_array)
        max_val = np.max(data_array)
        min_val = np.min(data_array)
        variance = np.var(data_array)
        energy = np.sum(np.square(data_array))
        
        # 增强特征1：过零率 (Zero Crossing Rate)
        zc = np.sum(np.diff(np.sign(data_centered)) != 0) / len(data_centered)
        
        # 增强特征2：波形长度 (Waveform Length)
        wl = np.sum(np.abs(np.diff(data_array)))
        
        return [rms, mean, std, max_val, min_val, variance, energy, zc, wl]
    
    def extract_dual_channel_features(self, ch1_data, ch2_data):
        """合成22维特征向量"""
        ch1_features = self.extract_single_channel_features(ch1_data)
        ch2_features = self.extract_single_channel_features(ch2_data)
        
        min_len = min(len(ch1_data), len(ch2_data))
        if min_len < 2:
            return np.concatenate([ch1_features, ch2_features, [0, 0, 0, 0]])
        
        ch1_array = np.array(ch1_data[:min_len])
        ch2_array = np.array(ch2_data[:min_len])
        
        # 相关性特征
        correlation = np.corrcoef(ch1_array, ch2_array)[0, 1]
        if np.isnan(correlation): correlation = 0
        
        # 比例与差异特征
        rms_ratio = ch1_features[0] / ch2_features[0] if ch2_features[0] != 0 else 0
        mean_diff = ch1_features[1] - ch2_features[1]
        std_ratio = ch1_features[2] / ch2_features[2] if ch2_features[2] != 0 else 0
        
        relation_features = [correlation, rms_ratio, mean_diff, std_ratio]
        
        return np.concatenate([ch1_features, ch2_features, relation_features])
    
    def load_training_data(self, data_folder='collected_data'):
        """加载数据并切分窗口"""
        features = []
        labels = []
        data_files = glob.glob(os.path.join(data_folder, "*.txt"))
        
        print(f"找到 {len(data_files)} 个数据文件")
        
        for file_path in data_files:
            try:
                data = pd.read_csv(file_path, header=None)
                if data.shape[1] < 2: continue
                
                ch1_data = data.iloc[:, 0].values.flatten()
                ch2_data = data.iloc[:, 1].values.flatten()
                
                # 标签识别逻辑
                filename = os.path.basename(file_path).lower()
                if 'normal' in filename or 'rest' in filename: label = 0
                elif 'smile' in filename or 'happy' in filename: label = 1
                elif 'left' in filename or 'l_paralysis' in filename: label = 2
                elif 'right' in filename or 'r_paralysis' in filename: label = 3
                else: continue
                
                # 50% 重叠的滑动窗口
                step = self.window_size // 2
                for i in range(0, len(ch1_data) - self.window_size, step):
                    ch1_window = ch1_data[i:i + self.window_size]
                    ch2_window = ch2_data[i:i + self.window_size]
                    
                    features.append(self.extract_dual_channel_features(ch1_window, ch2_window))
                    labels.append(label)
            except Exception as e:
                print(f"处理文件 {file_path} 出错: {e}")
                continue
        
        return np.array(features), np.array(labels)
    
    def train_model(self, data_folder='collected_data'):
        """执行模型训练与保存"""
        print("正在加载数据并提取特征...")
        X, y = self.load_training_data(data_folder)
        
        if len(X) == 0:
            print("错误：未找到有效的训练数据！")
            return False
        
        print(f"成功提取出 {len(X)} 个训练样本。")
        
        # 数据标准化
        X_scaled = self.scaler.fit_transform(X)
        
        # 划分训练集和测试集
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # 强化随机森林模型
        print("正在训练随机森林模型...")
        self.model = RandomForestClassifier(
            n_estimators=300,
            max_depth=20,
            min_samples_leaf=2,
            random_state=42
        )
        self.model.fit(X_train, y_train)
        
        # 评估模型
        y_pred = self.model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        print(f"\n训练完成！测试集准确率: {acc:.4%}")
        print("\n分类报告:")
        print(classification_report(y_test, y_pred, target_names=['正常', '笑容', '左侧', '右侧']))
        
        # 保存模型和配套的标准化器
        model_data = {
            'model': self.model,
            'scaler': self.scaler,
            'feature_names': self.feature_names,
            'window_size': self.window_size,
            'accuracy': acc
        }
        joblib.dump(model_data, 'dual_channel_facial_classifier.pkl')
        print(f"\n新模型已保存为 'dual_channel_facial_classifier.pkl'")
        return True

if __name__ == "__main__":
    classifier = DualChannelFacialClassifier()
    classifier.train_model()