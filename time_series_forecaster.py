import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional, Union
import pickle
import warnings
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
import matplotlib.pyplot as plt
import seaborn as sns

# Импортируем наши модели
from models import (
    create_default_models, 
    LinearRegressionModel, 
    RandomForestModel, 
    CatBoostModel,
    AutoARIMAModel,
    PyTorchLSTMModel,
    ModelEnsemble
)

# Подавляем предупреждения
warnings.filterwarnings('ignore')

class TimeSeriesForecaster:
    """
    Класс для прогнозирования временных рядов продаж в магазинах.
    
    Основные возможности:
    - Предобработка данных о продажах, ценах и праздниках
    - Обучение различных моделей прогнозирования
    - Оценка качества прогнозов
    - Сохранение и загрузка моделей
    - Прогнозирование на неделю, месяц и квартал
    """
    
    def __init__(self, store_id: str = "STORE_2"):
        """
        Инициализация класса.
        
        Args:
            store_id: ID магазина для анализа (STORE_1, STORE_2 или STORE_3)
        """
        self.store_id = store_id
        self.models = {}
        self.data = None
        self.features = None
        self.target_col = 'cnt'
        self.date_col = 'date'
        self.scaler = None
        self.feature_columns = []
        
        print(f"Инициализирован прогнозировщик для магазина: {store_id}")
    
    def load_and_preprocess_data(self, 
                                sales_path: str = "shop_sales.csv",
                                prices_path: str = "shop_sales_prices.csv", 
                                dates_path: str = "shop_sales_dates.csv") -> pd.DataFrame:
        """
        Загружает и предобрабатывает все данные.
        
        Args:
            sales_path: Путь к файлу с продажами
            prices_path: Путь к файлу с ценами
            dates_path: Путь к файлу с датами и праздниками
            
        Returns:
            Объединенный датафрейм с всеми данными
        """
        print("Загружаю данные...")
        
        # Загрузка данных
        sales_df = pd.read_csv(sales_path)
        prices_df = pd.read_csv(prices_path)
        dates_df = pd.read_csv(dates_path)
        
        # Фильтрация по выбранному магазину
        sales_df = sales_df[sales_df['store_id'] == self.store_id].copy()
        prices_df = prices_df[prices_df['store_id'] == self.store_id].copy()
        
        print(f"Данные по магазину {self.store_id}:")
        print(f"- Записей о продажах: {len(sales_df)}")
        print(f"- Записей о ценах: {len(prices_df)}")
        print(f"- Записей о датах: {len(dates_df)}")
        
        # Объединение данных
        # Сначала объединяем продажи с датами
        data = pd.merge(sales_df, dates_df, on='date_id', how='left')
        
        # Затем добавляем цены по неделям
        data = pd.merge(data, prices_df, on=['store_id', 'item_id', 'wm_yr_wk'], how='left')
        
        # Преобразование даты
        data['date'] = pd.to_datetime(data['date'])
        data = data.sort_values(['item_id', 'date']).reset_index(drop=True)
        
        print(f"Объединенный датасет: {len(data)} записей")
        print(f"Период данных: с {data['date'].min()} по {data['date'].max()}")
        
        self.data = data
        return data
    
    def create_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Создает признаки для модели машинного обучения.
        
        Args:
            data: Исходный датафрейм
            
        Returns:
            Датафрейм с добавленными признаками
        """
        print("Создаю признаки...")
        
        df = data.copy()
        
        # Временные признаки
        df['year'] = df['date'].dt.year
        df['month'] = df['date'].dt.month
        df['day'] = df['date'].dt.day
        df['day_of_week'] = df['date'].dt.dayofweek
        df['week_of_year'] = df['date'].dt.isocalendar().week
        df['quarter'] = df['date'].dt.quarter
        
        # Признаки праздников
        df['has_event'] = (~df['event_name_1'].isna()).astype(int)
        df['has_sporting_event'] = (df['event_type_1'] == 'Sporting').astype(int)
        df['has_cultural_event'] = (df['event_type_1'] == 'Cultural').astype(int)
        df['has_national_event'] = (df['event_type_1'] == 'National').astype(int)
        df['has_religious_event'] = (df['event_type_1'] == 'Religious').astype(int)
        
        # Cashback признаки
        cashback_col = f'CASHBACK_{self.store_id}'
        if cashback_col in df.columns:
            df['cashback'] = df[cashback_col]
        else:
            df['cashback'] = 0
        
        # Создаем лаговые признаки и скользящие средние для каждого товара
        df_list = []
        
        for item_id in df['item_id'].unique():
            item_df = df[df['item_id'] == item_id].copy()
            item_df = item_df.sort_values('date')
            
            # Лаговые признаки
            for lag in [1, 2, 3, 7, 14, 28]:
                item_df[f'cnt_lag_{lag}'] = item_df['cnt'].shift(lag)
                if 'sell_price' in item_df.columns:
                    item_df[f'price_lag_{lag}'] = item_df['sell_price'].shift(lag)
            
            # Скользящие средние (без утечки: считаем по сдвинутой серии)
            for window in [3, 7, 14, 28]:
                item_df[f'cnt_rolling_mean_{window}'] = item_df['cnt'].shift(1).rolling(window=window, min_periods=1).mean()
                item_df[f'cnt_rolling_std_{window}'] = item_df['cnt'].shift(1).rolling(window=window, min_periods=1).std()
                if 'sell_price' in item_df.columns:
                    # Для цен оставим как есть (цена на текущий день может быть известна заранее)
                    item_df[f'price_rolling_mean_{window}'] = item_df['sell_price'].rolling(window=window, min_periods=1).mean()

            # Признаки тренда (без утечки: дифференс по лагам)
            item_df['cnt_diff_1'] = item_df['cnt'].shift(1) - item_df['cnt'].shift(2)
            item_df['cnt_diff_7'] = item_df['cnt'].shift(7) - item_df['cnt'].shift(8)
            
            df_list.append(item_df)
        
        df = pd.concat(df_list, ignore_index=True)
        df = df.sort_values(['item_id', 'date']).reset_index(drop=True)
        
        # Заполняем пропуски
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        df[numeric_cols] = df[numeric_cols].fillna(0)
        
        # Кодируем категориальные признаки
        categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
        for col in categorical_cols:
            if col not in ['item_id', 'store_id', 'date', 'event_name_1', 'event_type_1', 'event_name_2', 'event_type_2']:
                # Простое label encoding для категориальных признаков
                df[col] = df[col].astype(str).astype('category').cat.codes
        
        # Определяем колонки с признаками (только числовые)
        feature_cols = [col for col in df.columns if col not in [
            'item_id', 'store_id', 'date_id', 'cnt', 'date', 
            'event_name_1', 'event_type_1', 'event_name_2', 'event_type_2'
        ]]
        
        # Убеждаемся, что все признаки числовые (создаем новый список, а не изменяем существующий)
        filtered_feature_cols = []
        for col in feature_cols:
            if df[col].dtype == 'object':
                print(f"Предупреждение: колонка {col} все еще содержит строки, пропускаем")
            else:
                filtered_feature_cols.append(col)
        feature_cols = filtered_feature_cols
        
        # Умная проверка на числовые типы
        numeric_feature_cols = []
        for col in feature_cols:
            # Проверяем, является ли колонка числовой (включая все int и float типы)
            if pd.api.types.is_numeric_dtype(df[col]):
                # Дополнительно проверяем, что это не boolean или datetime
                if not pd.api.types.is_bool_dtype(df[col]) and not pd.api.types.is_datetime64_any_dtype(df[col]):
                    numeric_feature_cols.append(col)
                else:
                    print(f"Пропускаем специальный тип: {col} (тип: {df[col].dtype})")
            else:
                print(f"Пропускаем нечисловую колонку: {col} (тип: {df[col].dtype})")
        
        self.feature_columns = numeric_feature_cols
        self.features = df
        
        print(f"Создано {len(numeric_feature_cols)} числовых признаков")
        if len(numeric_feature_cols) > 0:
            print(f"Список признаков: {numeric_feature_cols[:10]}...")  # Показываем первые 10
            
            # Показываем статистику по типам данных
            type_counts = {}
            for col in numeric_feature_cols:
                dtype_str = str(df[col].dtype)
                type_counts[dtype_str] = type_counts.get(dtype_str, 0) + 1
            print(f"Типы данных: {dict(type_counts)}")
        else:
            print("️ ВНИМАНИЕ: Не создано ни одного числового признака!")
            print("Все типы колонок:")
            for col in df.columns:
                is_numeric = pd.api.types.is_numeric_dtype(df[col])
                print(f"  {col}: {df[col].dtype} (числовой: {is_numeric})")
        
        return df
    
    def prepare_data_for_training(self, test_size: float = 0.2) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Подготавливает данные для обучения модели.
        
        Args:
            test_size: Размер тестовой выборки (по времени)
            
        Returns:
            X_train, X_test, y_train, y_test
        """
        if self.features is None:
            raise ValueError("Сначала нужно создать признаки с помощью create_features()")
        
        df = self.features.copy()
        
        # Сортируем по времени
        df = df.sort_values('date')
        
        # Разделяем по времени
        split_idx = int(len(df) * (1 - test_size))
        
        train_df = df.iloc[:split_idx]
        test_df = df.iloc[split_idx:]
        
        X_train = train_df[self.feature_columns].values
        X_test = test_df[self.feature_columns].values
        y_train = train_df[self.target_col].values
        y_test = test_df[self.target_col].values
        
        print(f"Размер обучающей выборки: {X_train.shape}")
        print(f"Размер тестовой выборки: {X_test.shape}")
        
        return X_train, X_test, y_train, y_test
    
    def calculate_metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """
        Вычисляет метрики качества прогноза.
        
        Args:
            y_true: Истинные значения
            y_pred: Прогнозируемые значения
            
        Returns:
            Словарь с метриками
        """
        mae = mean_absolute_error(y_true, y_pred)
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        
        # SMAPE (Symmetric Mean Absolute Percentage Error) - лучше для данных с нулями
        denominator = (np.abs(y_true) + np.abs(y_pred)) / 2
        # Избегаем деления на ноль: если и реальное и предсказанное значение равны 0, ошибка = 0
        smape_values = np.where(
            denominator == 0, 
            0, 
            np.abs(y_true - y_pred) / denominator
        )
        smape = np.mean(smape_values) * 100
        
        # R²
        ss_res = np.sum((y_true - y_pred) ** 2)
        ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
        r2 = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0
        
        return {
            'MAE': mae,
            'RMSE': rmse, 
            'SMAPE': smape,
            'R²': r2
        }
    
    def save_model(self, model_name: str, file_path: str):
        """
        Сохраняет обученную модель.
        
        Args:
            model_name: Название модели
            file_path: Путь для сохранения
        """
        if model_name not in self.models:
            raise ValueError(f"Модель {model_name} не найдена")
        
        model_data = {
            'model': self.models[model_name],
            'feature_columns': self.feature_columns,
            'store_id': self.store_id
        }
        
        with open(file_path, 'wb') as f:
            pickle.dump(model_data, f)
        
        print(f"Модель {model_name} сохранена в {file_path}")
    
    def load_model(self, model_name: str, file_path: str):
        """
        Загружает сохраненную модель.
        
        Args:
            model_name: Название для загруженной модели
            file_path: Путь к файлу модели
        """
        with open(file_path, 'rb') as f:
            model_data = pickle.load(f)
        
        self.models[model_name] = model_data['model']
        self.feature_columns = model_data['feature_columns']
        self.store_id = model_data['store_id']
        
        print(f"Модель {model_name} загружена из {file_path}")
    
    def train_models(self, model_types: List[str] = None, test_size: float = 0.2) -> Dict[str, Dict]:
        """
        Обучает выбранные типы моделей.
        
        Args:
            model_types: Список типов моделей ['linear', 'rf', 'catboost', 'arima', 'lstm', 'gru', 'ensemble']
            test_size: Размер тестовой выборки
            
        Returns:
            Словарь с результатами обучения
        """
        if self.features is None:
            raise ValueError("Сначала нужно создать признаки с помощью create_features()")
        
        if model_types is None:
            model_types = ['linear', 'rf', 'catboost']  # Базовые модели по умолчанию
        
        X_train, X_test, y_train, y_test = self.prepare_data_for_training(test_size)
        
        # Проверяем данные перед обучением
        print(f"Размер обучающих данных: X_train={X_train.shape}, y_train={y_train.shape}")
        print(f"Размер тестовых данных: X_test={X_test.shape}, y_test={y_test.shape}")
        print(f"Пример признаков: {self.feature_columns[:5] if len(self.feature_columns) > 0 else 'Нет признаков!'}")
        
        if len(self.feature_columns) == 0:
            raise ValueError("Нет числовых признаков для обучения! Проверьте метод create_features()")
        
        if X_train.shape[0] == 0 or X_train.shape[1] == 0:
            raise ValueError("Обучающие данные пустые!")
        
        results = {}
        
        for model_type in model_types:
            print(f"Обучаю модель: {model_type}")
            
            try:
                if model_type == 'linear':
                    model = LinearRegressionModel()
                    model.fit(X_train, y_train)
                    
                elif model_type == 'rf':
                    model = RandomForestModel(n_estimators=100, max_depth=10)
                    model.fit(X_train, y_train)
                    
                elif model_type == 'catboost':
                    model = CatBoostModel(n_estimators=100, max_depth=6)
                    model.fit(X_train, y_train)
                    
                elif model_type == 'arima':
                    # Обучение Auto-ARIMA по каждому item_id
                    model = AutoARIMAModel(seasonal=True, seasonal_periods=7)
                    # Передаём массив item_ids в том же порядке, что и y_train
                    train_df = self.features.sort_values('date').iloc[:len(y_train)]
                    item_ids_train = train_df['item_id'].values
                    model.fit(X_train, y_train, item_ids=item_ids_train)
                    
                elif model_type == 'lstm':
                    model = PyTorchLSTMModel(
                        sequence_length=min(30, len(y_train)//4),
                        model_type='LSTM',
                        epochs=50,
                        hidden_size=32,  # Уменьшаем для быстрого обучения
                        early_stopping=True,
                        patience=8,
                        min_delta=1e-4,
                        save_best_dir='best_weights'
                    )
                    # Передаём item_ids для пер-товарного обучения
                    train_df = self.features.sort_values('date').iloc[:len(y_train)]
                    item_ids_train = train_df['item_id'].values
                    model.fit(X_train, y_train, item_ids=item_ids_train)
                    
                elif model_type == 'gru':
                    model = PyTorchLSTMModel(
                        sequence_length=min(30, len(y_train)//4),
                        model_type='GRU',
                        epochs=50,
                        hidden_size=32,  # Уменьшаем для быстрого обучения
                        early_stopping=True,
                        patience=8,
                        min_delta=1e-4,
                        save_best_dir='best_weights'
                    )
                    # Передаём item_ids для пер-товарного обучения
                    train_df = self.features.sort_values('date').iloc[:len(y_train)]
                    item_ids_train = train_df['item_id'].values
                    model.fit(X_train, y_train, item_ids=item_ids_train)
                    
                elif model_type == 'ensemble':
                    # Создаем ансамбль из базовых моделей
                    ensemble_models = [
                        LinearRegressionModel(),
                        RandomForestModel(),
                        CatBoostModel()
                    ]
                    model = ModelEnsemble(ensemble_models)
                    model.fit(X_train, y_train)
                
                else:
                    print(f"Неизвестный тип модели: {model_type}")
                    continue
                
                # Сохраняем модель
                self.models[model_type] = model
                
                # Оценка качества - специальная обработка для разных типов моделей
                if model_type in ['arima']:
                    # Для ARIMA предсказываем по каждому товару блоком на весь горизонт
                    test_df = self.features.sort_values('date').iloc[len(y_train):].reset_index(drop=True)
                    y_pred = np.zeros(len(y_test), dtype=float)
                    unique_items = test_df['item_id'].unique()
                    for item_id in unique_items:
                        mask = (test_df['item_id'].values == item_id)
                        steps_item = int(np.sum(mask))
                        if steps_item == 0:
                            continue
                        try:
                            seq_pred = model.predict(None, steps=steps_item, item_ids=np.array([item_id]))
                            seq_pred = np.array(seq_pred).flatten()
                            if len(seq_pred) != steps_item:
                                # подгоняем длину при необходимости
                                seq_pred = np.resize(seq_pred, steps_item)
                            y_pred[mask] = seq_pred
                        except Exception as e:
                            print(f"Ошибка ARIMA предсказания для {item_id}: {e}")
                            y_pred[mask] = 1.0
                    
                elif model_type in ['lstm', 'gru']:
                    # Пер-товарное предсказание: по каждому item_id делаем многокроковый прогноз
                    y_pred = np.zeros_like(y_test, dtype=float)
                    df_sorted = self.features.sort_values('date').reset_index(drop=True)
                    train_df = df_sorted.iloc[:len(y_train)]
                    test_df = df_sorted.iloc[len(y_train):]
                    history_length = getattr(model, 'sequence_length', 30)

                    unique_items = test_df['item_id'].unique()
                    for item_id in unique_items:
                        mask = (test_df['item_id'].values == item_id)
                        steps_item = int(np.sum(mask))
                        if steps_item == 0:
                            continue
                        item_train_series = train_df[train_df['item_id'] == item_id]['cnt'].values
                        if len(item_train_series) == 0:
                            y_pred[mask] = 0.0
                            continue
                        hist = item_train_series[-history_length:]
                        try:
                            seq_pred = model.predict(None, y_history=hist, steps=steps_item, item_id=item_id)
                            seq_pred = np.array(seq_pred).flatten()
                            if len(seq_pred) != steps_item:
                                seq_pred = np.resize(seq_pred, steps_item)
                            y_pred[mask] = seq_pred
                        except Exception as e:
                            print(f"Ошибка {model_type} предсказания для {item_id}: {e}")
                            y_pred[mask] = 1.0
                else:
                    # Для остальных моделей стандартное предсказание
                    y_pred = model.predict(X_test)
                
                # Проверяем размерности перед вычислением метрик
                if len(y_pred) != len(y_test):
                    print(f"Предупреждение: размерности не совпадают y_test: {len(y_test)}, y_pred: {len(y_pred)}")
                    # Подгоняем размеры
                    min_len = min(len(y_test), len(y_pred))
                    y_test_adj = y_test[:min_len]
                    y_pred_adj = y_pred[:min_len]
                else:
                    y_test_adj = y_test
                    y_pred_adj = y_pred
                
                metrics = self.calculate_metrics(y_test_adj, y_pred_adj)
                
                results[model_type] = {
                    'model': model,
                    'metrics': metrics,
                    'predictions': y_pred_adj if 'y_pred_adj' in locals() else y_pred
                }
                
                print(f"Модель {model_type} обучена. RMSE: {metrics['RMSE']:.4f}, SMAPE: {metrics['SMAPE']:.2f}%")
                
            except Exception as e:
                print(f"Ошибка при обучении модели {model_type}: {str(e)}")
                print(f"Тип ошибки: {type(e).__name__}")
                import traceback
                print(f"Подробности: {traceback.format_exc()}")
                continue
        
        if not results:
            raise ValueError("Ни одна модель не смогла обучиться! Проверьте данные и логи ошибок.")
        
        return results

    def predict(self, model_name: str, X: np.ndarray) -> np.ndarray:
        """
        Делает прогноз с помощью указанной модели.
        
        Args:
            model_name: Название модели
            X: Матрица признаков
            
        Returns:
            Прогнозируемые значения
        """
        if model_name not in self.models:
            raise ValueError(f"Модель {model_name} не найдена")
        
        model = self.models[model_name]
        return model.predict(X)
    
    def forecast_periods(self, model_name: str, periods: List[str] = ['week', 'month', 'quarter']) -> Dict[str, pd.DataFrame]:
        """
        Делает прогнозы на разные периоды (неделя, месяц, квартал).
        
        Args:
            model_name: Название модели для прогнозирования
            periods: Список периодов ['week', 'month', 'quarter']
            
        Returns:
            Словарь с прогнозами для каждого периода
        """
        if self.features is None:
            raise ValueError("Сначала нужно подготовить данные")
        
        if model_name not in self.models:
            raise ValueError(f"Модель {model_name} не найдена")
        
        forecasts = {}
        period_days = {'week': 7, 'month': 30, 'quarter': 90}
        
        # Получаем последние данные для каждого товара
        latest_data = self.features.groupby('item_id').last().reset_index()
        
        for period in periods:
            if period not in period_days:
                continue
                
            days = period_days[period]
            print(f"Создаю прогноз на {period} ({days} дней)...")
            
            forecast_data = []
            
            for _, item_row in latest_data.iterrows():
                item_id = item_row['item_id']
                
                # Создаем прогнозы на каждый день периода
                for day_offset in range(1, days + 1):
                    # Создаем новую строку с признаками
                    future_row = item_row.copy()
                    
                    # Обновляем дату
                    future_date = item_row['date'] + timedelta(days=day_offset)
                    future_row['date'] = future_date
                    future_row['date_id'] = item_row['date_id'] + day_offset
                    
                    # Обновляем временные признаки
                    future_row['year'] = future_date.year
                    future_row['month'] = future_date.month
                    future_row['day'] = future_date.day
                    future_row['day_of_week'] = future_date.dayofweek
                    future_row['week_of_year'] = future_date.isocalendar().week
                    future_row['quarter'] = future_date.quarter
                    
                    # Подготавливаем признаки для модели
                    X_future = future_row[self.feature_columns].values.reshape(1, -1)
                    
                    try:
                        # Делаем прогноз
                        prediction = self.models[model_name].predict(X_future)[0]
                        future_row['cnt_predicted'] = max(0, prediction)  # Продажи не могут быть отрицательными
                    except Exception as e:
                        print(f"Ошибка при прогнозировании для {item_id} на день {day_offset}: {e}")
                        future_row['cnt_predicted'] = 0
                    
                    forecast_data.append(future_row)
            
            forecast_df = pd.DataFrame(forecast_data)
            forecasts[period] = forecast_df
            
            # Выводим краткую статистику по прогнозу
            total_forecast = forecast_df.groupby('date')['cnt_predicted'].sum()
            print(f"Прогноз на {period}: среднее {total_forecast.mean():.1f} продаж в день, "
                  f"всего {total_forecast.sum():.0f} продаж за период")
        
        return forecasts
    
    def evaluate_model_performance(self, model_name: str, test_size: float = 0.2) -> Dict:
        """
        Комплексная оценка качества модели.
        
        Args:
            model_name: Название модели для оценки
            test_size: Размер тестовой выборки
            
        Returns:
            Словарь с детальными метриками
        """
        if model_name not in self.models:
            raise ValueError(f"Модель {model_name} не найдена")
        
        X_train, X_test, y_train, y_test = self.prepare_data_for_training(test_size)
        
        # Прогнозы на тестовой выборке
        y_pred = self.models[model_name].predict(X_test)
        
        # Базовые метрики
        metrics = self.calculate_metrics(y_test, y_pred)
        
        # Дополнительные метрики
        # Точность по направлению (растет/падает)
        if len(y_test) > 1:
            actual_direction = np.diff(y_test) > 0
            pred_direction = np.diff(y_pred) > 0
            direction_accuracy = np.mean(actual_direction == pred_direction) * 100
            metrics['Direction_Accuracy'] = direction_accuracy
        
        # Анализ по товарам (если есть информация о товарах)
        if self.features is not None and 'item_id' in self.features.columns:
            test_df = self.features.tail(len(y_test)).copy()
            test_df['y_pred'] = y_pred
            
            item_metrics = []
            for item_id in test_df['item_id'].unique():
                item_data = test_df[test_df['item_id'] == item_id]
                if len(item_data) > 1:
                    item_mae = mean_absolute_error(item_data['cnt'], item_data['y_pred'])
                    item_metrics.append({'item_id': item_id, 'MAE': item_mae})
            
            if item_metrics:
                metrics['Item_Metrics'] = pd.DataFrame(item_metrics)
        
        return metrics
    
    def plot_forecast_results(self, y_true: np.ndarray, y_pred: np.ndarray, title: str = "Результаты прогнозирования"):
        """
        Строит график сравнения реальных и прогнозируемых значений.
        
        Args:
            y_true: Истинные значения
            y_pred: Прогнозируемые значения
            title: Заголовок графика
        """
        plt.figure(figsize=(12, 6))
        
        plt.subplot(1, 2, 1)
        plt.scatter(y_true, y_pred, alpha=0.5)
        plt.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'r--', lw=2)
        plt.xlabel('Истинные значения')
        plt.ylabel('Прогнозируемые значения')
        plt.title('Истинные vs Прогнозируемые')
        
        plt.subplot(1, 2, 2)
        residuals = y_true - y_pred
        plt.hist(residuals, bins=30, alpha=0.7)
        plt.xlabel('Остатки')
        plt.ylabel('Частота')
        plt.title('Распределение остатков')
        
        plt.suptitle(title)
        plt.tight_layout()
        plt.show()
        
    def get_feature_importance(self, model_name: str) -> pd.DataFrame:
        """
        Получает важность признаков модели (если поддерживается).
        
        Args:
            model_name: Название модели
            
        Returns:
            DataFrame с важностью признаков
        """
        if model_name not in self.models:
            raise ValueError(f"Модель {model_name} не найдена")
        
        model = self.models[model_name]
        
        if hasattr(model, 'feature_importances_'):
            importance_df = pd.DataFrame({
                'feature': self.feature_columns,
                'importance': model.feature_importances_
            }).sort_values('importance', ascending=False)
            
            return importance_df
        else:
            print(f"Модель {model_name} не поддерживает анализ важности признаков")
            return None
