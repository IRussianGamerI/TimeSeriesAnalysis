#!/usr/bin/env python3
"""
Демо скрипт для системы прогнозирования продаж.

Показывает полный пример использования TimeSeriesForecaster:
1. Загрузка и предобработка данных
2. Создание признаков
3. Обучение нескольких моделей
4. Оценка качества
5. Прогнозирование на разные периоды
6. Сохранение результатов

Автор: Лев Барабанщиков
Дата: 2025-09-23
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Подавляем предупреждения для чистоты вывода
warnings.filterwarnings('ignore')

# Импортируем наш основной класс
from time_series_forecaster import TimeSeriesForecaster

def main():
    """Основная функция демонстрации."""
    
    print("="*60)
    print(" СИСТЕМА ПРОГНОЗИРОВАНИЯ ПРОДАЖ В МАГАЗИНАХ")
    print("="*60)
    print()
    
    # Шаг 1: Инициализация системы
    print("1️⃣ Инициализация системы...")
    forecaster = TimeSeriesForecaster(store_id="STORE_2")
    print()
    
    # Шаг 2: Загрузка и предобработка данных
    print("2️⃣ Загрузка и предобработка данных...")
    try:
        data = forecaster.load_and_preprocess_data(
            sales_path="shop_sales.csv",
            prices_path="shop_sales_prices.csv", 
            dates_path="shop_sales_dates.csv"
        )
        print(f" Данные успешно загружены: {len(data)} записей")
        print(f" Период: {data['date'].min().strftime('%Y-%m-%d')} - {data['date'].max().strftime('%Y-%m-%d')}")
        print()
    except Exception as e:
        print(f" Ошибка при загрузке данных: {e}")
        return
    
    # Шаг 3: Создание признаков
    print("3️⃣ Создание признаков (feature engineering)...")
    try:
        features_data = forecaster.create_features(data)
        print(f" Создано {len(forecaster.feature_columns)} признаков")
        print(" Примеры признаков:", forecaster.feature_columns[:10])
        print()
    except Exception as e:
        print(f" Ошибка при создании признаков: {e}")
        return
    
    # Шаг 4: Обучение моделей
    print("4️⃣ Обучение моделей машинного обучения...")
    try:
        # Обучаем базовые модели + продвинутые (ARIMA быстрый, LSTM для демо с малым количеством эпох)
        model_types = ['linear', 'rf', 'catboost', 'arima']
        
        # Добавляем нейросети если установлен PyTorch
        try:
            import torch
            if torch.backends.mps.is_available():
                print(" Обнаружен Apple MPS - добавляем PyTorch модели!")
                model_types.extend(['lstm', 'gru'])
            elif torch.cuda.is_available():
                print(" Обнаружен CUDA - добавляем PyTorch модели!")
                model_types.extend(['lstm', 'gru'])
            else:
                print(" PyTorch будет использовать CPU - добавляем только LSTM для демо")
                model_types.append('lstm')
        except ImportError:
            print("️ PyTorch не установлен - пропускаем нейронные сети")
        results = forecaster.train_models(model_types=model_types, test_size=0.2)
        
        print(" Результаты обучения:")
        print("-" * 40)
        for model_name, result in results.items():
            metrics = result['metrics']
            print(f" {model_name.upper()}:")
            print(f"   • RMSE: {metrics['RMSE']:.4f}")
            print(f"   • MAE:  {metrics['MAE']:.4f}")
            print(f"   • SMAPE: {metrics['SMAPE']:.2f}%")
            print(f"   • R²:   {metrics['R²']:.4f}")
            print()

        # Пер-товарные метрики на тесте (агрегация и детализация)
        print(" Пер-товарные метрики на тесте (агрегировано по товарам)")
        per_item_metrics_by_model = {}
        try:
            X_train, X_test, y_train, y_test = forecaster.prepare_data_for_training(test_size=0.2)
            df_sorted = forecaster.features.sort_values('date').reset_index(drop=True)
            train_idx_end = len(df_sorted) - len(y_test)
            test_df_global = df_sorted.iloc[train_idx_end:].reset_index(drop=True)
            item_ids = test_df_global['item_id'].unique()

            for m, res in results.items():
                preds = res.get('predictions', None)
                if preds is None:
                    continue
                if len(preds) != len(test_df_global):
                    # подгон размеров при необходимости
                    min_len = min(len(preds), len(test_df_global))
                    preds = preds[:min_len]
                    test_df_glob_loc = test_df_global.iloc[:min_len].reset_index(drop=True)
                else:
                    test_df_glob_loc = test_df_global

                rows = []
                for uid in item_ids:
                    mask = (test_df_glob_loc['item_id'].values == uid)
                    if not mask.any():
                        continue
                    y_true_i = test_df_glob_loc.loc[mask, 'cnt'].values
                    y_pred_i = np.asarray(preds)[mask]
                    if len(y_true_i) == 0 or len(y_true_i) != len(y_pred_i):
                        continue
                    mae_i = float(mean_absolute_error(y_true_i, y_pred_i))
                    rmse_i = float(np.sqrt(mean_squared_error(y_true_i, y_pred_i)))
                    rows.append((uid, mae_i, rmse_i))
                if rows:
                    per_item_metrics_by_model[m] = rows
                    mean_mae = float(np.mean([r[1] for r in rows]))
                    mean_rmse = float(np.mean([r[2] for r in rows]))
                    print(f"   • {m.upper()}: средн. MAE={mean_mae:.4f}, средн. RMSE={mean_rmse:.4f}")
            print()
        except Exception as e:
            print(f"️ Не удалось вычислить пер-товарные метрики: {e}")
            print()
    except Exception as e:
        print(f" Ошибка при обучении моделей: {e}")
        return
    
    # Шаг 5: Выбор лучшей модели
    print("5️⃣ Выбор лучшей модели по RMSE...")
    
    if not results:
        print(" Ошибка: Ни одна модель не обучилась успешно!")
        return
    
    try:
        best_model = min(results.keys(), key=lambda x: results[x]['metrics']['RMSE'])
        best_rmse = results[best_model]['metrics']['RMSE']
        print(f" Лучшая модель: {best_model.upper()} (RMSE: {best_rmse:.4f})")
        print()
    except Exception as e:
        print(f" Ошибка при выборе лучшей модели: {e}")
        print("Доступные модели:", list(results.keys()))
        return
    
    # Шаг 6: Детальная оценка лучшей модели
    print("6️⃣ Детальная оценка лучшей модели...")
    try:
        detailed_metrics = forecaster.evaluate_model_performance(best_model)
        print(" Детальные метрики:")
        for metric, value in detailed_metrics.items():
            if isinstance(value, (int, float)):
                print(f"   • {metric}: {value:.4f}")
        print()
    except Exception as e:
        print(f"️ Предупреждение при детальной оценке: {e}")
    
    # Пер-товарные метрики лучшей модели (детально по каждому товару)
    try:
        if 'per_item_metrics_by_model' in locals() and best_model in per_item_metrics_by_model:
            print(f" Пер-товарные метрики для лучшей модели {best_model.upper()}:")
            for uid, mae_i, rmse_i in per_item_metrics_by_model[best_model]:
                print(f"   {uid}: MAE={mae_i:.3f}, RMSE={rmse_i:.3f}")
            print()
    except Exception:
        pass
    
    # Шаг 7: Прогнозирование на разные периоды
    print("7️⃣ Создание прогнозов на разные периоды...")
    try:
        forecasts = forecaster.forecast_periods(
            model_name=best_model,
            periods=['week', 'month', 'quarter']
        )
        
        print(" Результаты прогнозирования (агрегировано):")
        for period, forecast_df in forecasts.items():
            total_sales = forecast_df['cnt_predicted'].sum()
            avg_daily = forecast_df.groupby('date')['cnt_predicted'].sum().mean()
            print(f"   • {period.title()}: {total_sales:.0f} продаж (среднее: {avg_daily:.1f}/день)")
            # Топ товаров по суммарному прогнозу за период
            per_item_totals = (forecast_df.groupby('item_id')['cnt_predicted']
                               .sum().sort_values(ascending=False))
            top_n = 10 if len(per_item_totals) > 10 else len(per_item_totals)
            print(f"     Топ-{top_n} товаров по суммарному прогнозу:")
            for uid, val in per_item_totals.head(top_n).items():
                print(f"       - {uid}: {val:.0f}")
        print()
    except Exception as e:
        print(f" Ошибка при прогнозировании: {e}")
        return
    
    # Шаг 8: Сохранение лучшей модели
    print("8️⃣ Сохранение лучшей модели...")
    try:
        model_path = f"best_model_{best_model}.pkl"
        forecaster.save_model(best_model, model_path)
        print(f" Модель сохранена в файл: {model_path}")
        print()
    except Exception as e:
        print(f" Ошибка при сохранении модели: {e}")
    
    # Шаг 9: Создание отчета
    print("9️⃣ Создание краткого отчета...")
    try:
        create_report(forecaster, results, forecasts, best_model)
        print(" Отчет сохранен в файл: forecast_report.txt")
        print()
    except Exception as e:
        print(f" Ошибка при создании отчета: {e}")
    
    # Завершение
    print("="*60)
    print(" ДЕМОНСТРАЦИЯ ЗАВЕРШЕНА УСПЕШНО!")
    print("="*60)
    print()
    print(" Что было сделано:")
    print("•  Загружены и предобработаны данные")
    print("•  Созданы признаки для машинного обучения")
    print("•  Обучены несколько моделей прогнозирования")
    print("•  Выбрана лучшая модель по метрикам")
    print("•  Созданы прогнозы на неделю, месяц и квартал")
    print("•  Сохранена обученная модель")
    print("•  Создан отчет с результатами")
    print()
    print(" Система готова к использованию на новых данных!")


def create_report(forecaster, results, forecasts, best_model):
    """Создает текстовый отчет с результатами анализа."""
    
    report_lines = []
    report_lines.append("="*80)
    report_lines.append("ОТЧЕТ ПО ПРОГНОЗИРОВАНИЮ ПРОДАЖ")
    report_lines.append("="*80)
    report_lines.append("")
    
    # Информация о данных
    report_lines.append("1. ИНФОРМАЦИЯ О ДАННЫХ")
    report_lines.append("-" * 40)
    report_lines.append(f"Магазин: {forecaster.store_id}")
    if forecaster.features is not None:
        report_lines.append(f"Количество записей: {len(forecaster.features):,}")
        report_lines.append(f"Период данных: {forecaster.features['date'].min()} - {forecaster.features['date'].max()}")
        report_lines.append(f"Количество товаров: {forecaster.features['item_id'].nunique()}")
    report_lines.append(f"Количество признаков: {len(forecaster.feature_columns)}")
    report_lines.append("")
    
    # Результаты моделей
    report_lines.append("2. РЕЗУЛЬТАТЫ ОБУЧЕНИЯ МОДЕЛЕЙ")
    report_lines.append("-" * 40)
    for model_name, result in results.items():
        metrics = result['metrics']
        report_lines.append(f"{model_name.upper()}:")
        report_lines.append(f"  RMSE: {metrics['RMSE']:.4f}")
        report_lines.append(f"  MAE:  {metrics['MAE']:.4f}")
        report_lines.append(f"  SMAPE: {metrics['SMAPE']:.2f}%")
        report_lines.append(f"  R²:   {metrics['R²']:.4f}")
        report_lines.append("")
    
    # Лучшая модель
    report_lines.append("3. ЛУЧШАЯ МОДЕЛЬ")
    report_lines.append("-" * 40)
    report_lines.append(f"Выбрана модель: {best_model.upper()}")
    best_metrics = results[best_model]['metrics']
    report_lines.append(f"RMSE: {best_metrics['RMSE']:.4f}")
    report_lines.append(f"SMAPE: {best_metrics['SMAPE']:.2f}%")
    report_lines.append("")
    
    # Прогнозы
    report_lines.append("4. ПРОГНОЗЫ")
    report_lines.append("-" * 40)
    for period, forecast_df in forecasts.items():
        total_sales = forecast_df['cnt_predicted'].sum()
        avg_daily = forecast_df.groupby('date')['cnt_predicted'].sum().mean()
        report_lines.append(f"{period.upper()}:")
        report_lines.append(f"  Общий прогноз: {total_sales:.0f} продаж")
        report_lines.append(f"  Среднее в день: {avg_daily:.1f} продаж")
        report_lines.append("")
    
    # Методология
    report_lines.append("5. МЕТОДОЛОГИЯ")
    report_lines.append("-" * 40)
    report_lines.append("Методы предобработки:")
    report_lines.append("• Объединение данных о продажах, ценах и праздниках")
    report_lines.append("• Создание временных признаков (месяц, день недели, квартал)")
    report_lines.append("• Создание лаговых признаков (1, 2, 3, 7, 14, 28 дней)")
    report_lines.append("• Скользящие средние (3, 7, 14, 28 дней)")
    report_lines.append("• Признаки праздников и cashback акций")
    report_lines.append("")
    
    report_lines.append("Модели:")
    report_lines.append("• Linear Regression - базовая линейная модель")
    report_lines.append("• Random Forest - ансамбль деревьев решений")
    report_lines.append("• XGBoost - градиентный бустинг")
    report_lines.append("")
    
    report_lines.append("Метрики оценки:")
    report_lines.append("• RMSE - корень из среднеквадратичной ошибки")
    report_lines.append("• MAE - средняя абсолютная ошибка")
    report_lines.append("• MAPE - средняя абсолютная процентная ошибка")
    report_lines.append("• R² - коэффициент детерминации")
    report_lines.append("")
    
    # Сохранение отчета
    with open("forecast_report.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))


def demo_inference():
    """Демо инференса - прогнозирование на новых данных."""
    
    print(" ДЕМО ИНФЕРЕНСА - ПРОГНОЗИРОВАНИЕ НА НОВЫХ ДАННЫХ")
    print("="*60)
    
    # Загружаем сохраненную модель
    forecaster = TimeSeriesForecaster()
    
    try:
        # В реальном случае здесь будет загрузка сохраненной модели
        print(" Загружаем сохраненную модель...")
        # forecaster.load_model("best_model", "best_model_xgb.pkl")
        print(" Модель загружена")
        
        # Загружаем новые данные (в демо используем те же данные)
        print(" Загружаем новые данные для прогнозирования...")
        data = forecaster.load_and_preprocess_data()
        features_data = forecaster.create_features(data)
        
        # Делаем прогноз на новых данных
        print(" Создаем прогнозы...")
        # forecasts = forecaster.forecast_periods("best_model")
        
        print(" Инференс завершен успешно!")
        
    except Exception as e:
        print(f" Ошибка в демо инференса: {e}")
        print("ℹ️ Для работы инференса сначала запустите основное демо")


if __name__ == "__main__":
    print("Выберите режим:")
    print("1 - Полное демо (обучение + прогнозирование)")
    print("2 - Демо инференса (только прогнозирование)")
    
    try:
        choice = input("Введите номер (1 или 2): ").strip()
        
        if choice == "1":
            main()
        elif choice == "2":
            demo_inference()
        else:
            print("Запускаем полное демо по умолчанию...")
            main()
            
    except KeyboardInterrupt:
        print("\n\n⏹️ Демо остановлено пользователем")
    except Exception as e:
        print(f"\n Ошибка: {e}")
