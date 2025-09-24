#!/usr/bin/env python3
"""
Тест работы PyTorch с Apple MPS.
Проверяет доступность и производительность MPS для обучения моделей.
"""

import time
import numpy as np

def test_mps_availability():
    """Проверяет доступность MPS."""
    print(" ТЕСТ APPLE MPS")
    print("="*50)
    
    try:
        import torch
        print(f" PyTorch {torch.__version__} установлен")
        
        # Проверяем MPS
        if torch.backends.mps.is_available():
            print(" Apple MPS доступен!")
            
            # Создаем тестовые данные
            device_mps = torch.device("mps")
            device_cpu = torch.device("cpu")
            
            print("\n Сравнение производительности:")
            test_tensor_operations(device_cpu, "CPU")
            test_tensor_operations(device_mps, "Apple MPS")
            
            print("\n Тест простой нейронной сети:")
            test_simple_model(device_cpu, "CPU")
            test_simple_model(device_mps, "Apple MPS")
            
        else:
            print(" Apple MPS недоступен")
            if torch.cuda.is_available():
                print(" CUDA доступен вместо MPS")
            else:
                print(" Только CPU доступен")
                
    except ImportError:
        print(" PyTorch не установлен")
        print("Установите: pip install torch")

def test_tensor_operations(device, device_name):
    """Тестирует базовые операции с тензорами."""
    import torch
    
    size = 1000
    start_time = time.time()
    
    # Создание больших тензоров
    a = torch.randn(size, size, device=device)
    b = torch.randn(size, size, device=device)
    
    # Матричное умножение
    c = torch.matmul(a, b)
    
    # Синхронизация (важно для MPS)
    if device.type == 'mps':
        torch.mps.synchronize()
    elif device.type == 'cuda':
        torch.cuda.synchronize()
    
    end_time = time.time()
    print(f"  {device_name}: {end_time - start_time:.4f}s для матричного умножения {size}x{size}")

def test_simple_model(device, device_name):
    """Тестирует простую модель."""
    import torch
    import torch.nn as nn
    
    class SimpleNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Sequential(
                nn.Linear(10, 50),
                nn.ReLU(),
                nn.Linear(50, 1)
            )
        
        def forward(self, x):
            return self.fc(x)
    
    # Создаем модель и данные
    model = SimpleNet().to(device)
    x = torch.randn(100, 10, device=device)
    y = torch.randn(100, 1, device=device)
    
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    
    start_time = time.time()
    
    # Обучаем 100 итераций
    for _ in range(100):
        optimizer.zero_grad()
        pred = model(x)
        loss = criterion(pred, y)
        loss.backward()
        optimizer.step()
    
    # Синхронизация
    if device.type == 'mps':
        torch.mps.synchronize()
    elif device.type == 'cuda':
        torch.cuda.synchronize()
    
    end_time = time.time()
    print(f"  {device_name}: {end_time - start_time:.4f}s для 100 итераций обучения")

def test_time_series_model():
    """Тестирует нашу LSTM модель."""
    print("\n Тест TimeSeriesForecaster с PyTorch:")
    print("-" * 40)
    
    try:
        from time_series_forecaster import TimeSeriesForecaster
        import torch
        
        if torch.backends.mps.is_available():
            print(" Создаем тестовые данные...")
            
            # Создаем синтетические данные
            np.random.seed(42)
            dates = pd.date_range('2020-01-01', periods=200, freq='D')
            synthetic_data = pd.DataFrame({
                'date': dates,
                'cnt': np.random.poisson(5, 200) + np.sin(np.arange(200) * 0.1) * 2
            })
            
            print(" Инициализируем прогнозировщик...")
            forecaster = TimeSeriesForecaster()
            
            # Простой тест без полной предобработки
            y = synthetic_data['cnt'].values
            X = np.random.randn(len(y), 5)  # Фиктивные признаки
            
            print(" Тестируем PyTorch LSTM...")
            from models import PyTorchLSTMModel
            
            model = PyTorchLSTMModel(
                sequence_length=10,
                epochs=20,
                hidden_size=16,
                model_type='LSTM'
            )
            
            model.fit(X, y)
            prediction = model.predict(X[-10:], y_history=y[-15:])
            
            print(f" Прогноз создан: {prediction}")
            print(" PyTorch LSTM работает с MPS!")
        else:
            print("️ MPS недоступен для полного теста")
            
    except Exception as e:
        print(f" Ошибка в тесте: {e}")

if __name__ == "__main__":
    test_mps_availability()
    
    # Дополнительный тест нашей системы
    try:
        import pandas as pd
        test_time_series_model()
    except ImportError:
        print("\n️ pandas не установлен - пропускаем тест системы")
    
    print("\n" + "="*50)
    print(" Тестирование завершено!")
