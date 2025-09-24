"""
Модули различных моделей для прогнозирования временных рядов.
"""

import numpy as np
import pandas as pd
import os
import pickle
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
import catboost as cb
from sklearn.model_selection import GridSearchCV
import warnings
warnings.filterwarnings('ignore')

try:
    from statsmodels.tsa.arima.model import ARIMA
    from statsmodels.tsa.seasonal import seasonal_decompose
    STATSMODELS_AVAILABLE = True
except ImportError:
    STATSMODELS_AVAILABLE = False
    print("Предупреждение: statsmodels не установлен. ARIMA модели будут недоступны.")

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset
    from tqdm import tqdm
    PYTORCH_AVAILABLE = True
    
    # Проверяем доступность MPS для Apple Silicon
    if torch.backends.mps.is_available():
        DEVICE = torch.device("mps")
        print(" Используем Apple MPS для ускорения PyTorch!")
    elif torch.cuda.is_available():
        DEVICE = torch.device("cuda")
        print(" Используем CUDA для ускорения PyTorch!")
    else:
        DEVICE = torch.device("cpu")
        print(" Используем CPU для PyTorch")
        
except ImportError:
    PYTORCH_AVAILABLE = False
    DEVICE = None
    print("Предупреждение: PyTorch не установлен. LSTM/GRU модели будут недоступны.")

try:
    from pmdarima import auto_arima
    from pmdarima.arima import ARIMA as PMDARIMA
    PMDARIMA_AVAILABLE = True
except ImportError:
    PMDARIMA_AVAILABLE = False
    print("Предупреждение: pmdarima не установлен. Продвинутые ARIMA модели будут недоступны.")


class BaseModel:
    """Базовый класс для всех моделей."""
    
    def __init__(self, name: str):
        self.name = name
        self.model = None
        self.is_fitted = False
    
    def fit(self, X, y):
        """Обучает модель."""
        raise NotImplementedError
    
    def predict(self, X):
        """Делает прогноз."""
        if not self.is_fitted:
            raise ValueError("Модель не обучена. Сначала вызовите fit()")
        # Базовый класс только проверяет состояние, реализация в дочерних классах


class LinearRegressionModel(BaseModel):
    """Модель линейной регрессии."""
    
    def __init__(self):
        super().__init__("Linear Regression")
        self.model = LinearRegression()
        self.scaler = StandardScaler()
    
    def fit(self, X, y):
        """Обучает линейную регрессию."""
        X_scaled = self.scaler.fit_transform(X)
        self.model.fit(X_scaled, y)
        self.is_fitted = True
        return self
    
    def predict(self, X):
        """Делает прогноз с помощью линейной регрессии."""
        if not self.is_fitted:
            raise ValueError("Модель не обучена. Сначала вызовите fit()")
        X_scaled = self.scaler.transform(X)
        predictions = self.model.predict(X_scaled)
        return np.maximum(predictions, 0)  # Продажи не могут быть отрицательными


class RandomForestModel(BaseModel):
    """Модель случайного леса."""
    
    def __init__(self, n_estimators=100, max_depth=10, random_state=42):
        super().__init__("Random Forest")
        self.model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state,
            n_jobs=-1
        )
    
    def fit(self, X, y):
        """Обучает случайный лес."""
        self.model.fit(X, y)
        self.is_fitted = True
        return self
    
    def predict(self, X):
        """Делает прогноз с помощью случайного леса."""
        if not self.is_fitted:
            raise ValueError("Модель не обучена. Сначала вызовите fit()")
        predictions = self.model.predict(X)
        return np.maximum(predictions, 0)  # Продажи не могут быть отрицательными
    
    @property
    def feature_importances_(self):
        """Возвращает важность признаков."""
        if self.is_fitted:
            return self.model.feature_importances_
        return None


class CatBoostModel(BaseModel):
    """Модель CatBoost."""
    
    def __init__(self, n_estimators=100, max_depth=6, learning_rate=0.1, random_state=42):
        super().__init__("CatBoost")
        self.model = cb.CatBoostRegressor(
            iterations=n_estimators,
            depth=max_depth,
            learning_rate=learning_rate,
            random_seed=random_state,
            verbose=False,  # Убираем вывод процесса обучения
            allow_writing_files=False  # Не создаем файлы логов
        )
    
    def fit(self, X, y):
        """Обучает CatBoost."""
        self.model.fit(X, y)
        self.is_fitted = True
        return self
    
    def predict(self, X):
        """Делает прогноз с помощью CatBoost."""
        if not self.is_fitted:
            raise ValueError("Модель не обучена. Сначала вызовите fit()")
        predictions = self.model.predict(X)
        return np.maximum(predictions, 0)  # Продажи не могут быть отрицательными
    
    @property
    def feature_importances_(self):
        """Возвращает важность признаков."""
        if self.is_fitted:
            return self.model.get_feature_importance()
        return None


class AutoARIMAModel(BaseModel):
    """Продвинутая ARIMA модель с автоматическим подбором параметров."""
    
    def __init__(self, seasonal=True, stepwise=True, suppress_warnings=True, seasonal_periods: int = 7):
        super().__init__("Auto-ARIMA")
        if not PMDARIMA_AVAILABLE:
            raise ImportError("Для использования Auto-ARIMA необходимо установить pmdarima")
        
        self.seasonal = seasonal
        self.stepwise = stepwise
        self.suppress_warnings = suppress_warnings
        self.seasonal_periods = seasonal_periods
        self.models_by_item = {}
        self.model = None
    
    def fit(self, X, y, item_ids=None):
        """
        Обучает Auto-ARIMA модель с автоматическим подбором параметров.
        
        Args:
            X: Матрица признаков (не используется для ARIMA)
            y: Целевая переменная
            item_ids: ID товаров для группировки данных
        """
        print(" Подбираем оптимальные параметры ARIMA...")
        
        if item_ids is None:
            # Обучаем одну общую модель
            try:
                self.model = auto_arima(
                    y,
                    seasonal=self.seasonal,
                    m=self.seasonal_periods if self.seasonal else 1,
                    stepwise=self.stepwise,
                    suppress_warnings=self.suppress_warnings,
                    error_action='ignore',
                    max_p=3, max_q=3, max_P=2, max_Q=2, max_d=2, max_D=1,
                    start_p=0, start_q=0, start_P=0, start_Q=0
                )
                print(f" Найдены оптимальные параметры: {self.model.order}")
                self.is_fitted = True
            except Exception as e:
                print(f" Ошибка при обучении Auto-ARIMA: {e}")
                # Fallback на простую ARIMA
                from statsmodels.tsa.arima.model import ARIMA
                self.model = ARIMA(y, order=(1, 1, 1)).fit()
                self.is_fitted = True
        else:
            # Обучаем отдельную модель для каждого товара
            unique_items = np.unique(item_ids)
            print(f" Обучаем ARIMA для {len(unique_items)} товаров...")
            
            for i, item_id in enumerate(unique_items):
                item_mask = item_ids == item_id
                item_y = y[item_mask]
                
                if len(item_y) < 10:  # Слишком мало данных
                    self.models_by_item[item_id] = np.mean(item_y)
                    continue
                
                try:
                    item_model = auto_arima(
                        item_y,
                        seasonal=self.seasonal,
                        m=self.seasonal_periods if self.seasonal else 1,
                        stepwise=True,
                        suppress_warnings=True,
                        error_action='ignore',
                        max_p=2, max_q=2, max_d=2,
                        start_p=0, start_q=0
                    )
                    self.models_by_item[item_id] = item_model
                except Exception as e:
                    # Fallback на среднее значение
                    self.models_by_item[item_id] = np.mean(item_y)
                    
                if (i + 1) % 5 == 0:
                    print(f"   Обработано {i + 1}/{len(unique_items)} товаров")
            
            self.is_fitted = True
            print(" Auto-ARIMA модели обучены для всех товаров")
        
        return self
    
    def predict(self, X, steps=1, item_ids=None):
        """
        Делает прогноз с помощью Auto-ARIMA.
        
        Args:
            X: Матрица признаков (не используется для ARIMA)
            steps: Количество шагов для прогноза
            item_ids: ID товаров для группировки
        """
        if not self.is_fitted:
            raise ValueError("Модель не обучена. Сначала вызовите fit()")
        
        if item_ids is None:
            # Простой прогноз
            if hasattr(self.model, 'predict'):
                try:
                    forecast = self.model.predict(n_periods=steps)
                    # Обеспечиваем правильный формат возвращаемых данных
                    if isinstance(forecast, (list, np.ndarray)):
                        return np.maximum(forecast, 0)
                    else:
                        return np.maximum(np.array([forecast] * steps), 0)
                except Exception as e:
                    print(f"Ошибка ARIMA predict: {e}")
                    # Fallback: возвращаем среднее значение
                    return np.array([1.0] * steps)
            else:
                return np.array([0] * steps)
        else:
            # Прогноз для каждого товара.
            # Сценарии:
            # 1) Если item_ids — массив из одного item_id: вернуть вектор длины steps
            # 2) Если item_ids содержит несколько item_id: вернуть массив длины len(unique(item_ids)),
            #    где для каждого item_id считается первый шаг или усреднение. Для нашего использования в форкастере
            #    мы передаем массив из одного item_id и steps=N, чтобы получить последовательность.
            unique_items = np.unique(item_ids)
            if len(unique_items) == 1:
                item_id = unique_items[0]
                model = self.models_by_item.get(item_id, None)
                if hasattr(model, 'predict'):
                    try:
                        preds = model.predict(n_periods=steps)
                        preds = np.array(preds).flatten()
                        preds = np.maximum(preds, 0)
                        if len(preds) != steps:
                            preds = np.resize(preds, steps)
                        return preds
                    except Exception:
                        pass
                # Fallback: среднее значение, если модель — число или ошибки прогноза
                base = float(model) if isinstance(model, (int, float)) else 0.0
                return np.array([max(base, 0.0)] * steps)

            # Для нескольких товаров вернём по одному шагу каждому (используется редко)
            predictions = []
            for item_id in unique_items:
                model = self.models_by_item.get(item_id, None)
                if hasattr(model, 'predict'):
                    try:
                        pred = model.predict(n_periods=1)
                        val = float(pred[0]) if isinstance(pred, (list, np.ndarray)) and len(pred) > 0 else float(pred)
                    except Exception:
                        val = float(model) if isinstance(model, (int, float)) else 0.0
                else:
                    val = float(model) if isinstance(model, (int, float)) else 0.0
                predictions.append(max(val, 0.0))
            return np.array(predictions)


class LSTMNet(nn.Module):
    """PyTorch LSTM сеть."""
    
    def __init__(self, input_size=1, hidden_size=64, num_layers=2, dropout=0.2):
        super(LSTMNet, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, 
                           batch_first=True, dropout=dropout)
        self.dropout = nn.Dropout(dropout)
        self.linear = nn.Linear(hidden_size, 1)
        
    def forward(self, x):
        # x shape: (batch_size, sequence_length, input_size)
        lstm_out, _ = self.lstm(x)
        # Берем последний выход
        out = self.dropout(lstm_out[:, -1, :])
        out = self.linear(out)
        return out


class GRUNet(nn.Module):
    """PyTorch GRU сеть."""
    
    def __init__(self, input_size=1, hidden_size=64, num_layers=2, dropout=0.2):
        super(GRUNet, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        self.gru = nn.GRU(input_size, hidden_size, num_layers, 
                         batch_first=True, dropout=dropout)
        self.dropout = nn.Dropout(dropout)
        self.linear = nn.Linear(hidden_size, 1)
        
    def forward(self, x):
        # x shape: (batch_size, sequence_length, input_size)
        gru_out, _ = self.gru(x)
        # Берем последний выход
        out = self.dropout(gru_out[:, -1, :])
        out = self.linear(out)
        return out


class PyTorchLSTMModel(BaseModel):
    """PyTorch LSTM/GRU модель с поддержкой MPS и пер-товарным масштабированием."""
    
    def __init__(self, sequence_length=30, hidden_size=64, num_layers=2, 
                 epochs=100, batch_size=32, learning_rate=0.001, model_type='LSTM',
                 early_stopping=True, patience=10, min_delta=0.0, save_best_dir: str = None):
        super().__init__(f"PyTorch-{model_type}")
        if not PYTORCH_AVAILABLE:
            raise ImportError("Для использования PyTorch моделей необходимо установить torch")
        
        self.sequence_length = sequence_length
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.model_type = model_type
        self.device = DEVICE
        
        self.scaler = None  # будет создан под конкретный товар
        self.model = None
        self.current_item_id = None
        self.early_stopping = early_stopping
        self.patience = patience
        self.min_delta = min_delta
        self.save_best_dir = save_best_dir
        # Хранилища для пер-товарного обучения
        self.models_by_item = {}
        self.scalers_by_item = {}
    
    def create_sequences(self, data):
        """Создает последовательности для RNN."""
        X, y = [], []
        for i in range(self.sequence_length, len(data)):
            X.append(data[i-self.sequence_length:i])
            y.append(data[i])
        return np.array(X), np.array(y)
    
    def fit(self, X, y, item_id: str = None, item_ids: np.ndarray = None):
        """Обучает PyTorch LSTM/GRU модель.
        Варианты:
        - Если передан item_ids: обучает отдельную модель и скейлер для каждого товара
        - Если передан item_id: обучает одну модель под конкретный товар
        - Иначе: обучает одну общую модель (не рекомендуется для высокого качества)
        """
        print(f" Обучаем {self.model_type} на {self.device}")

        from sklearn.preprocessing import StandardScaler

        def _fit_on_series(y_series: np.ndarray, item_label: str = None):
            scaler_local = StandardScaler()
            y_scaled_local = scaler_local.fit_transform(y_series.reshape(-1, 1)).flatten()
            X_seq_local, y_seq_local = self.create_sequences(y_scaled_local)
            if len(X_seq_local) == 0:
                return None, scaler_local

            X_tensor_local = torch.FloatTensor(X_seq_local).unsqueeze(-1).to(self.device)
            y_tensor_local = torch.FloatTensor(y_seq_local).unsqueeze(-1).to(self.device)

            if self.model_type == 'LSTM':
                model_local = LSTMNet(
                    input_size=1,
                    hidden_size=self.hidden_size,
                    num_layers=self.num_layers,
                    dropout=0.2 if self.num_layers > 1 else 0
                ).to(self.device)
            else:
                model_local = GRUNet(
                    input_size=1,
                    hidden_size=self.hidden_size,
                    num_layers=self.num_layers,
                    dropout=0.2 if self.num_layers > 1 else 0
                ).to(self.device)

            # Разделение на train/val для ранней остановки
            val_len = max(1, int(0.1 * len(X_tensor_local))) if self.early_stopping else 0
            if val_len > 0 and val_len < len(X_tensor_local):
                train_X = X_tensor_local[:-val_len]
                train_y = y_tensor_local[:-val_len]
                val_X = X_tensor_local[-val_len:]
                val_y = y_tensor_local[-val_len:]
            else:
                train_X = X_tensor_local
                train_y = y_tensor_local
                val_X = None
                val_y = None

            dataset_local = TensorDataset(train_X, train_y)
            dataloader_local = DataLoader(dataset_local, batch_size=self.batch_size, shuffle=True)

            criterion_local = nn.MSELoss()
            optimizer_local = optim.Adam(model_local.parameters(), lr=self.learning_rate)
            scheduler_local = optim.lr_scheduler.ReduceLROnPlateau(optimizer_local, 'min', patience=10)

            model_local.train()
            best_loss = float('inf')
            best_state_dict = None
            epochs_no_improve = 0
            for epoch in tqdm(range(self.epochs), desc=f"Обучение {self.model_type}"):
                epoch_loss_local = 0
                for batch_X, batch_y in dataloader_local:
                    optimizer_local.zero_grad()
                    outputs_local = model_local(batch_X)
                    loss_local = criterion_local(outputs_local, batch_y)
                    loss_local.backward()
                    torch.nn.utils.clip_grad_norm_(model_local.parameters(), max_norm=1.0)
                    optimizer_local.step()
                    epoch_loss_local += loss_local.item()

                avg_loss_local = epoch_loss_local / max(1, len(dataloader_local))

                # Оценка на валидации
                if val_X is not None:
                    model_local.eval()
                    with torch.no_grad():
                        val_pred = model_local(val_X)
                        val_loss_local = criterion_local(val_pred, val_y).item()
                    model_local.train()
                    monitor_loss = val_loss_local
                else:
                    monitor_loss = avg_loss_local

                scheduler_local.step(monitor_loss)

                improved = (best_loss - monitor_loss) > self.min_delta
                if improved:
                    best_loss = monitor_loss
                    best_state_dict = {k: v.detach().cpu().clone() for k, v in model_local.state_dict().items()}
                    epochs_no_improve = 0
                    # Сохраняем лучшие веса и скейлер на диск, если указана директория
                    if self.save_best_dir is not None:
                        os.makedirs(self.save_best_dir, exist_ok=True)
                        label = str(item_label) if item_label is not None else 'global'
                        weight_path = os.path.join(self.save_best_dir, f"{self.model_type}_best_{label}.pt")
                        torch.save(best_state_dict, weight_path)
                        scaler_path = os.path.join(self.save_best_dir, f"{self.model_type}_scaler_{label}.pkl")
                        with open(scaler_path, 'wb') as f:
                            pickle.dump(scaler_local, f)
                else:
                    epochs_no_improve += 1

                if (epoch + 1) % 20 == 0:
                    if val_X is not None:
                        print(f"Epoch {epoch+1}/{self.epochs}, TrainLoss: {avg_loss_local:.6f}, ValLoss: {monitor_loss:.6f}")
                    else:
                        print(f"Epoch {epoch+1}/{self.epochs}, Loss: {avg_loss_local:.6f}")

                # Ранняя остановка
                if self.early_stopping and epochs_no_improve >= self.patience:
                    break

            # Загружаем лучшие веса, если они найдены
            if best_state_dict is not None:
                model_local.load_state_dict(best_state_dict)

            return model_local, scaler_local

        # Мульти-товарное обучение
        if item_ids is not None:
            unique_items = np.unique(item_ids)
            self.models_by_item = {}
            self.scalers_by_item = {}
            for uid in unique_items:
                mask = item_ids == uid
                y_series = y[mask]
                if len(y_series) <= 1:
                    continue
                try:
                    model_local, scaler_local = _fit_on_series(y_series, item_label=uid)
                    if model_local is not None:
                        self.models_by_item[uid] = model_local
                        self.scalers_by_item[uid] = scaler_local
                except Exception as e:
                    print(f"️ Пропускаем {uid} из-за ошибки обучения: {e}")

            # Флаг пригодности модели: если хотя бы один товар обучен
            self.is_fitted = len(self.models_by_item) > 0
            return self

        # Обучение на одном товаре (или общее)
        self.current_item_id = item_id
        model_single, scaler_single = _fit_on_series(y, item_label=item_id)
        if model_single is None:
            raise ValueError("Недостаточно данных для создания последовательностей")
        self.model = model_single
        self.scaler = scaler_single
        if item_id is not None:
            self.models_by_item[item_id] = self.model
            self.scalers_by_item[item_id] = self.scaler
        self.is_fitted = True
        return self
    
    def predict(self, X=None, y_history=None, steps=1, item_id: str = None):
        """
        Делает прогноз с помощью PyTorch LSTM/GRU.
        
        Args:
            X: Матрица признаков (не используется напрямую, может быть None)
            y_history: История значений для создания последовательностей
            steps: Количество шагов для прогноза
            item_id: Идентификатор товара (для ясности, при необходимости)
        """
        if not self.is_fitted:
            raise ValueError("Модель не обучена. Сначала вызовите fit()")
        
        if y_history is None:
            raise ValueError(f"Для {self.model_type} необходима история значений")
        
        with torch.no_grad():
            # Если X передан как массив с одним элементом, используем его для количества предсказаний
            if X is not None and hasattr(X, 'shape') and len(X.shape) > 0:
                steps = X.shape[0] if X.shape[0] > 0 else 1
            
            # Выбор модели и скейлера: пер-товарный или общий
            local_model = None
            local_scaler = None
            if self.models_by_item and item_id is not None and item_id in self.models_by_item:
                local_model = self.models_by_item[item_id]
                local_scaler = self.scalers_by_item.get(item_id, self.scaler)
            else:
                local_model = self.model
                local_scaler = self.scaler

            if local_model is None or local_scaler is None:
                # Fallback: наивный прогноз средним по истории
                mean_val = float(np.mean(y_history)) if len(y_history) > 0 else 0.0
                return np.array([max(mean_val, 0.0)] * steps)

            local_model.eval()

            # Нормализация истории
            y_scaled = local_scaler.transform(y_history.reshape(-1, 1)).flatten()
            
            # Создание последовательности
            if len(y_scaled) < self.sequence_length:
                # Если данных мало, дополняем средним значением
                pad_length = self.sequence_length - len(y_scaled)
                pad_value = np.mean(y_scaled) if len(y_scaled) > 0 else 0
                y_scaled = np.concatenate([np.full(pad_length, pad_value), y_scaled])
            
            predictions = []
            current_sequence = y_scaled[-self.sequence_length:].copy()
            
            # Генерируем предсказания пошагово
            for _ in range(steps):
                # Подготавливаем входной тензор
                X_tensor = torch.FloatTensor(current_sequence).unsqueeze(0).unsqueeze(-1).to(self.device)
                
                # Делаем предсказание
                prediction_scaled = local_model(X_tensor).cpu().numpy()
                prediction = local_scaler.inverse_transform(prediction_scaled.reshape(-1, 1))
                pred_value = max(prediction.flatten()[0], 0)
                
                predictions.append(pred_value)
                
                # Обновляем последовательность для следующего предсказания
                # Добавляем предсказанное значение в нормализованном виде
                pred_scaled = local_scaler.transform([[pred_value]])[0, 0]
                current_sequence = np.append(current_sequence[1:], pred_scaled)
            
            return np.array(predictions)


class ModelEnsemble:
    """Ансамбль моделей для улучшения качества прогнозов."""
    
    def __init__(self, models: list, weights=None):
        """
        Инициализация ансамбля.
        
        Args:
            models: Список моделей
            weights: Веса для каждой модели (если None, то равные веса)
        """
        self.models = models
        self.weights = weights if weights is not None else [1.0 / len(models)] * len(models)
        self.is_fitted = False
    
    def fit(self, X, y, **kwargs):
        """Обучает все модели в ансамбле."""
        for model in self.models:
            try:
                model.fit(X, y, **kwargs)
            except Exception as e:
                print(f"Ошибка при обучении модели {model.name}: {e}")
        
        self.is_fitted = True
        return self
    
    def predict(self, X, **kwargs):
        """Делает взвешенный прогноз всех моделей."""
        if not self.is_fitted:
            raise ValueError("Ансамбль не обучен")
        
        predictions = []
        valid_weights = []
        
        for model, weight in zip(self.models, self.weights):
            try:
                pred = model.predict(X, **kwargs)
                predictions.append(pred)
                valid_weights.append(weight)
            except Exception as e:
                print(f"Ошибка при прогнозировании модели {model.name}: {e}")
        
        if not predictions:
            raise ValueError("Ни одна модель не смогла сделать прогноз")
        
        # Нормализация весов
        valid_weights = np.array(valid_weights)
        valid_weights = valid_weights / valid_weights.sum()
        
        # Взвешенное усреднение
        ensemble_prediction = np.zeros_like(predictions[0])
        for pred, weight in zip(predictions, valid_weights):
            ensemble_prediction += pred * weight
        
        return ensemble_prediction


def create_default_models():
    """Создает набор моделей по умолчанию."""
    models = []
    
    # Всегда доступные модели
    models.extend([
        LinearRegressionModel(),
        RandomForestModel(),
        CatBoostModel()
    ])
    
    # Модели временных рядов
    if PMDARIMA_AVAILABLE:
        models.append(AutoARIMAModel())
    
    if PYTORCH_AVAILABLE:
        models.extend([
            PyTorchLSTMModel(model_type='LSTM'),
            PyTorchLSTMModel(model_type='GRU')
        ])
    
    return models
