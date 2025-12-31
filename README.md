# Facial-EMG-Stroke-Monitor
A passive bio-sensing system using bilateral facial EMG electrodes to detect acute stroke onset through muscle asymmetry. Designed for solitary high-risk individuals.
A real-time bilateral facial EMG monitoring system designed to detect acute stroke onset through muscle asymmetry patterns. Built for passive monitoring of solitary high-risk individuals using Arduino-based hardware and machine learning classification.

## System Overview

This project implements a non-invasive biomonitoring system that continuously analyzes facial muscle activity from both sides of the face. By detecting asymmetrical muscle patterns characteristic of stroke symptoms, the system provides early warning capabilities for individuals at elevated stroke risk.

**Key Capabilities:**
- Dual-channel EMG signal acquisition at 500Hz effective sampling rate
- Real-time 22-dimensional feature extraction from time-domain signals
- Random Forest classifier achieving baseline accuracy on 4-class facial state recognition
- Automated data collection pipeline with pre-labeled training modes
- Live visualization of bilateral EMG signals with instant classification feedback

## Hardware Requirements

- **Microcontroller:** Arduino Uno/Nano (ATmega328P)
- **EMG Sensors:** 2x analog EMG modules (e.g., MyoWare, Grove EMG)
- **Electrodes:** Disposable Ag/AgCl surface electrodes
- **Connection:** USB serial interface (default: COM7, configurable)
- **Power:** 5V via USB or external supply

**Electrode Placement:**
- Channel 1 (A0): Right facial muscle (e.g., zygomaticus major)
- Channel 2 (A1): Left facial muscle (symmetric placement)
- Ground reference: Mastoid process or forehead

## Software Dependencies

```bash
pip install numpy pandas matplotlib scikit-learn pyserial joblib
```

**Python Version:** 3.7+

**Platform Support:** Windows, macOS, Linux (with platform-specific font handling)

## Architecture

### 1. Signal Acquisition (`EMG.ino`)
- Reads analog values from A0 and A1 at ~2ms intervals
- Transmits comma-separated values over serial: `value1,value2\n`
- Minimal latency design for real-time responsiveness

### 2. Data Collection (`data_collector.py`)
- **Automatic Labeling System:** Press number keys to trigger 10-second labeled recordings
  - `1`: Normal resting state (`normal_rest`)
  - `2`: Smile expression (`smile_happy`)
  - `3`: Simulated left-side paralysis (`left_paralysis`)
  - `4`: Simulated right-side paralysis (`right_paralysis`)
- **Live Visualization:** Dual-channel waveform display with 1000-sample rolling window
- **File Output:** Timestamped CSVs in `collected_data/` directory
- **Controls:** 
  - `r`: Resume real-time monitoring mode
  - `q`: Quit program

### 3. Model Training (`model_trainer.py`)

**Feature Engineering (22 dimensions):**

*Per-Channel Features (9 each):*
- RMS (Root Mean Square)
- Statistical moments (mean, std, variance)
- Range (max, min)
- Signal energy
- Zero-crossing rate (ZCR)
- Waveform length (WL)

*Inter-Channel Features (4):*
- Cross-correlation coefficient
- RMS amplitude ratio
- Mean amplitude difference
- Standard deviation ratio

**Classification Pipeline:**
- Sliding window segmentation (300 samples, 50% overlap)
- StandardScaler normalization
- Random Forest (300 trees, max_depth=20)
- 80/20 train-test split with stratification
- Model persistence via joblib serialization

### 4. Real-Time Analysis (`realtime_analyzer.py`)
- Loads trained classifier and scaler from `.pkl` file
- Maintains synchronized 300-sample rolling buffers
- Performs inference at 10Hz (100ms intervals)
- Displays prediction confidence scores and extracted features
- Color-coded alerts (green: normal states, red: paralysis detection)

## Quick Start

### 1. Hardware Setup
Upload `EMG.ino` to your Arduino and verify serial output in the IDE's Serial Monitor. Attach EMG sensors to analog pins A0 and A1 with proper electrode placement on facial muscles.

### 2. Collect Training Data
```bash
python data_collector.py
```
- Perform each facial expression for multiple 10-second recordings
- Aim for 5-10 samples per class for initial training
- Ensure consistent electrode placement across sessions

### 3. Train Classifier
```bash
python model_trainer.py
```
Expected output includes classification report and saved model file `dual_channel_facial_classifier.pkl`.

### 4. Run Real-Time Detection
```bash
python realtime_analyzer.py
```
Monitor live predictions and feature values. Close Arduino Serial Monitor before running to avoid port conflicts.

## Configuration

**Serial Port:** Modify `port='COM7'` in Python scripts to match your system:
- Windows: `COM3`, `COM4`, etc.
- macOS: `/dev/tty.usbserial-*` or `/dev/cu.usbmodem*`
- Linux: `/dev/ttyUSB0` or `/dev/ttyACM0`

**Window Size:** Currently set to 300 samples (~0.6 seconds at 500Hz). Adjust in `model_trainer.py` and `realtime_analyzer.py` for different temporal resolutions.

**Prediction Rate:** Change `prediction_interval` in `realtime_analyzer.py` (default: 0.1s)

## Workflow Diagram

```
Arduino (EMG.ino)
    ↓ Serial @ 9600 baud
data_collector.py → collected_data/*.txt
    ↓ Labeled datasets
model_trainer.py → dual_channel_facial_classifier.pkl
    ↓ Trained model
realtime_analyzer.py → Live predictions
```

## Limitations & Considerations

- **Proof-of-Concept:** Not clinically validated; intended for research/educational use
- **Environmental Sensitivity:** Motion artifacts, electrode contact quality affect signal
- **Individual Variation:** Model trained on one person may not generalize to others
- **Latency:** ~100-150ms total system delay (acceptable for monitoring, not emergency response)
- **False Positives:** Voluntary asymmetric expressions (e.g., winking) trigger alerts

## Future Enhancements

- [ ] Multi-user model with transfer learning
- [ ] Baseline calibration during initialization
- [ ] Alert threshold configuration and notification system
- [ ] Integration with wireless transmission (ESP32/BLE)
- [ ] Extended feature set (frequency domain, wavelet transforms)
- [ ] Long-term trend analysis and historical logging

## Clinical Context

This system targets detection of **facial droop**, one component of the FAST (Face-Arms-Speech-Time) stroke assessment. While EMG asymmetry can indicate neuromuscular disruption, clinical diagnosis requires comprehensive evaluation. This tool serves as a supplementary monitoring layer, not a replacement for medical intervention.

## License

Open source under MIT License. Contributions welcome.

## Acknowledgments

Developed as an assistive technology prototype for passive health monitoring in solitary high-risk populations.

---

**Contact:** For technical questions or collaboration inquiries, please open an issue in this repository.
