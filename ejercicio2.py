#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Ejercicio 2: Mejora del Modelo de Fuga de Clientes - Seguros de Autos
=====================================================================

Este ejercicio mejora el modelo anterior aplicando técnicas avanzadas para incrementar
la tasa de acierto y optimizar las estrategias de retención.

Mejoras implementadas:
- Técnicas de balanceo de clases (SMOTE, ADASYN, etc.)
- Modelos de ensamblaje (Voting, Stacking, Bagging)
- Técnicas adicionales de precisión (Grid Search, Feature Selection)
- Calibración de probabilidades
- Análisis de rentabilidad con variable beneficio
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier, BaggingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score, brier_score_loss
from sklearn.feature_selection import SelectKBest, f_classif, RFE
from sklearn.calibration import CalibratedClassifierCV
from imblearn.over_sampling import SMOTE, ADASYN, BorderlineSMOTE
from imblearn.under_sampling import RandomUnderSampler
from imblearn.combine import SMOTETomek, SMOTEENN
import warnings
warnings.filterwarnings('ignore')

# Configuración de pandas para mejor visualización
pd.set_option('display.max_columns', None)
pd.set_option('display.width', None)
pd.set_option('display.max_colwidth', None)

def main():
    print("="*80)
    print("EJERCICIO 2: MEJORA DEL MODELO DE FUGA DE CLIENTES")
    print("="*80)
    
    # =============================================================================
    # 1. CARGA Y PREPARACIÓN DE DATOS (REPLICANDO EJERCICIO 1)
    # =============================================================================
    
    print("\n1. Cargando y preparando datos...")
    
    # Cargar datos principales
    df = pd.read_csv('BBDD_anulaciones.tab', sep='\t', encoding='latin-1')
    print(f"Datos principales: {df.shape[0]} filas, {df.shape[1]} columnas")
    
    # Cargar datos sociodemográficos adicionales
    try:
        df_extra = pd.read_csv('BBDD_extra.tab', sep='\t', encoding='latin-1')
        print(f"Datos sociodemográficos: {df_extra.shape[0]} filas, {df_extra.shape[1]} columnas")
        
        # Merge con datos principales usando codigo_zona
        if 'codigo_zona' in df.columns and 'codigo_zona' in df_extra.columns:
            df = df.merge(df_extra, on='codigo_zona', how='left')
            print(f"Después del merge: {df.shape[0]} filas, {df.shape[1]} columnas")
            
            # Selecciono solo las 10 columnas más correlacionadas del dataset extra por eficiencia en el
            # modelo y sobretodo el balanceado y posterior entrenamiento
            print("Seleccionando las 10 columnas más correlacionadas del dataset extra...")
            
            # Identificar columnas del dataset extra (excluyendo codigo_zona)
            extra_cols = [col for col in df_extra.columns if col != 'codigo_zona']
            
            # Calcular correlaciones con la variable objetivo
            correlations_extra = {}
            for col in extra_cols:
                if col in df.columns and df[col].dtype in ['int64', 'float64']:
                    try:
                        corr = df[col].corr(df['anula'])
                        if not np.isnan(corr):
                            correlations_extra[col] = abs(corr)
                    except:
                        continue
            
            # Seleccionar las 10 columnas más correlacionadas
            top_10_extra = sorted(correlations_extra.items(), key=lambda x: x[1], reverse=True)[:10]
            selected_extra_cols = [col for col, _ in top_10_extra]
            
            print(f"Top 10 columnas más correlacionadas del dataset extra:")
            for i, (col, corr) in enumerate(top_10_extra, 1):
                print(f"  {i}. {col}: {corr:.4f}")
            
            # Mantener solo las columnas originales + las 10 seleccionadas
            original_cols = [col for col in df.columns if col not in df_extra.columns or col == 'codigo_zona']
            df = df[original_cols + selected_extra_cols]
            print(f"Dataset final: {df.shape[0]} filas, {df.shape[1]} columnas")
            
        else:
            print("No se encontró columna de unión, continuando sin datos extra")
    except Exception as e:
        print(f"No se pudieron cargar datos sociodemográficos adicionales: {e}")
    
    # Replicar limpieza del ejercicio 1
    df_clean = df.copy()
    
    # Identificar variables numéricas y categóricas
    numeric_cols = df_clean.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df_clean.select_dtypes(include=['object']).columns.tolist()
    
    # Manejar valores faltantes
    for col in numeric_cols:
        if df_clean[col].isnull().sum() > 0:
            median_val = df_clean[col].median()
            df_clean[col].fillna(median_val, inplace=True)
    
    for col in categorical_cols:
        if df_clean[col].isnull().sum() > 0:
            mode_val = df_clean[col].mode().iloc[0] if not df_clean[col].mode().empty else 'Unknown'
            df_clean[col].fillna(mode_val, inplace=True)
    
    # Eliminar columna VC si existe
    if 'VC' in df_clean.columns:
        df_clean = df_clean.drop(columns=['VC'])
    
    # Corregir edades erróneas
    if 'edad_cliente' in df_clean.columns:
        edades_erroneas = df_clean[df_clean['edad_cliente'] > 100]
        if len(edades_erroneas) > 0:
            edad_mediana = df_clean[df_clean['edad_cliente'] <= 100]['edad_cliente'].median()
            df_clean.loc[df_clean['edad_cliente'] > 100, 'edad_cliente'] = edad_mediana
    
    # Crear variables derivadas (replicando ejercicio 1)
    df_clean['ratio_siniestros_prima'] = np.where(
        df_clean['prima'] > 0, 
        df_clean['Importe_siniestros'] / df_clean['prima'], 
        0
    )
    
    df_clean['grupo_edad'] = pd.cut(df_clean['edad_cliente'], 
                                   bins=[0, 25, 35, 50, 100], 
                                   labels=['1', '2', '3', '4'])
    
    df_clean['grupo_prima'] = pd.cut(df_clean['prima'], 
                                    bins=[0, 200, 400, 600, 10000], 
                                    labels=['1', '2', '3', '4'])
    
    df_clean['grupo_antiguedad'] = pd.cut(df_clean['antig_cliente'], 
                                         bins=[0, 1, 5, 10, 100], 
                                         labels=['1', '2', '3', '4'])
    
    df_clean['tiene_siniestros'] = (df_clean['siniestros_ultimo_anyo'] > 0).astype(int)
    df_clean['multiples_polizas'] = (df_clean['Polizas_AUTO'] > 1).astype(int)
    
    # Codificar variables categóricas
    label_encoders = {}
    for col in categorical_cols:
        if col in df_clean.columns:
            le = LabelEncoder()
            df_clean[col] = le.fit_transform(df_clean[col].astype(str))
            label_encoders[col] = le
    
    # Preparar variables predictoras
    feature_cols = [col for col in df_clean.columns if col not in ['id_poliza', 'anula']]
    X = df_clean[feature_cols]
    y = df_clean['anula']
    
    # Eliminar filas con valores faltantes
    mask = ~(X.isnull().any(axis=1) | y.isnull())
    X = X[mask]
    y = y[mask]
    
    # Asegurar que todas las variables sean numéricas
    for col in X.columns:
        X[col] = pd.to_numeric(X[col], errors='coerce')
    
    # Eliminar filas con valores NaN después de la conversión
    mask = ~(X.isnull().any(axis=1) | y.isnull())
    X = X[mask]
    y = y[mask]
    
    print(f"Variables predictoras: {X.shape[1]}")
    print(f"Observaciones finales: {X.shape[0]}")
    print(f"Distribución de clases: {dict(y.value_counts())}")
    print(f"Tasa de anulaciones: {y.mean()*100:.2f}%")
    
    # División en train/test
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # =============================================================================
    # 2. ANÁLISIS DE DESBALANCEO Y TÉCNICAS DE BALANCEO
    # =============================================================================
    
    print("\n2. Analizando desbalanceo y aplicando técnicas de balanceo...")
    
    # Análisis del desbalanceo
    print(f"Distribución en entrenamiento: {y_train.value_counts()}")
    print(f"Ratio de desbalanceo: {y_train.value_counts()[0] / y_train.value_counts()[1]:.1f}:1")
    
    # Técnicas de balanceo a probar
    balancing_techniques = {
        'Original': None,
        'SMOTE': SMOTE(random_state=42),
        'ADASYN': ADASYN(random_state=42),
        'BorderlineSMOTE': BorderlineSMOTE(random_state=42),
        'SMOTETomek': SMOTETomek(random_state=42),
        'SMOTEENN': SMOTEENN(random_state=42),
        'RandomUnderSampler': RandomUnderSampler(random_state=42)
    }
    
    # Evaluar técnicas de balanceo
    balance_results = {}
    
    for name, technique in balancing_techniques.items():
        print(f"Evaluando {name}...")
        
        if technique is None:
            X_train_bal, y_train_bal = X_train, y_train
        else:
            X_train_bal, y_train_bal = technique.fit_resample(X_train, y_train)
        
        # Entrenar modelo base (Logistic Regression)
        model = LogisticRegression(random_state=42, max_iter=1000)
        model.fit(X_train_bal, y_train_bal)
        
        # Evaluar
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        auc = roc_auc_score(y_test, y_pred_proba)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        
        balance_results[name] = {
            'auc': auc,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'train_size': len(X_train_bal)
        }
        
        print(f"  AUC: {auc:.4f}, F1: {f1:.4f}, Train size: {len(X_train_bal)}")
    
    # Seleccionar mejor técnica de balanceo
    best_balance = max(balance_results.keys(), key=lambda x: balance_results[x]['f1'])
    print(f"\nMejor técnica de balanceo: {best_balance} (F1: {balance_results[best_balance]['f1']:.4f})")
    
    # Aplicar mejor técnica de balanceo
    if best_balance != 'Original':
        best_technique = balancing_techniques[best_balance]
        X_train_balanced, y_train_balanced = best_technique.fit_resample(X_train, y_train)
    else:
        X_train_balanced, y_train_balanced = X_train, y_train
    
    # =============================================================================
    # 3. MODELOS DE ENSAMBLAJE
    # =============================================================================
    
    print("\n3. Implementando modelos de ensamblaje...")
    
    # Escalado para modelos que lo requieren
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_balanced)
    X_test_scaled = scaler.transform(X_test)
    
    # Modelos base
    base_models = {
        'LogisticRegression': LogisticRegression(random_state=42, max_iter=1000),
        'RandomForest': RandomForestClassifier(random_state=42, n_estimators=100),
        'GradientBoosting': GradientBoostingClassifier(random_state=42, n_estimators=100),
        'SVM': SVC(random_state=42, probability=True),
        'NaiveBayes': GaussianNB()
    }
    
    # 1. Voting Classifier (Solo Soft - Hard no tiene predict_proba)
    voting_soft = VotingClassifier(
        estimators=[
            ('lr', LogisticRegression(random_state=42, max_iter=1000)),
            ('rf', RandomForestClassifier(random_state=42, n_estimators=100)),
            ('gb', GradientBoostingClassifier(random_state=42, n_estimators=100))
        ],
        voting='soft'
    )
    
    # 2. Bagging Classifier
    bagging = BaggingClassifier(
        estimator=LogisticRegression(random_state=42, max_iter=1000),
        n_estimators=10,
        random_state=42
    )
    
    # 3. Stacking Classifier (usando Logistic Regression como meta-clasificador)
    from sklearn.ensemble import StackingClassifier
    
    stacking = StackingClassifier(
        estimators=[
            ('lr', LogisticRegression(random_state=42, max_iter=1000)),
            ('rf', RandomForestClassifier(random_state=42, n_estimators=100)),
            ('gb', GradientBoostingClassifier(random_state=42, n_estimators=100))
        ],
        final_estimator=LogisticRegression(random_state=42, max_iter=1000),
        cv=5
    )
    
    # Evaluar modelos de ensamblaje
    ensemble_models = {
        'Voting_Soft': voting_soft,
        'Bagging': bagging,
        'Stacking': stacking
    }
    
    ensemble_results = {}
    
    for name, model in ensemble_models.items():
        print(f"Entrenando {name}...")
        
        try:
            # Determinar si necesita escalado
            needs_scaling = name in ['Voting_Soft', 'Stacking']
            
            if needs_scaling:
                model.fit(X_train_scaled, y_train_balanced)
                y_pred = model.predict(X_test_scaled)
                y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
            else:
                model.fit(X_train_balanced, y_train_balanced)
                y_pred = model.predict(X_test)
                y_pred_proba = model.predict_proba(X_test)[:, 1]
            
            # Métricas
            auc = roc_auc_score(y_test, y_pred_proba)
            precision = precision_score(y_test, y_pred)
            recall = recall_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred)
            
            ensemble_results[name] = {
                'model': model,
                'auc': auc,
                'precision': precision,
                'recall': recall,
                'f1': f1,
                'predictions': y_pred,
                'probabilities': y_pred_proba,
                'needs_scaling': needs_scaling
            }
            
            print(f"  AUC: {auc:.4f}, F1: {f1:.4f}")
            
        except Exception as e:
            print(f"  Error: {str(e)}")
            continue
    
    # =============================================================================
    # 4. MODELO BASE DEL EJERCICIO 1 PARA COMPARACIÓN
    # =============================================================================
    
    print("\n4. Entrenando modelo base del ejercicio 1 para comparación...")
    
    # Crear escalador separado para datos originales (sin balancear)
    scaler_base = StandardScaler()
    X_train_scaled_base = scaler_base.fit_transform(X_train)
    X_test_scaled_base = scaler_base.transform(X_test)
    
    # Modelo base: Logistic Regression simple (como en ejercicio 1)
    base_model = LogisticRegression(random_state=42, max_iter=1000)
    base_model.fit(X_train_scaled_base, y_train)  # Sin balanceo
    
    # Evaluar modelo base
    base_y_pred = base_model.predict(X_test_scaled_base)
    base_y_pred_proba = base_model.predict_proba(X_test_scaled_base)[:, 1]
    
    base_auc = roc_auc_score(y_test, base_y_pred_proba)
    base_precision = precision_score(y_test, base_y_pred)
    base_recall = recall_score(y_test, base_y_pred)
    base_f1 = f1_score(y_test, base_y_pred)
    
    print(f"Modelo base (Ejercicio 1): AUC={base_auc:.4f}, F1={base_f1:.4f}")
    
    # =============================================================================
    # 5. TÉCNICAS ADICIONALES DE PRECISIÓN
    # =============================================================================
    
    print("\n4. Aplicando técnicas adicionales de precisión...")
    
    # Selección de características
    print("Aplicando selección de características...")
    
    # Método 1: SelectKBest
    selector_kbest = SelectKBest(score_func=f_classif, k=20)
    X_train_selected = selector_kbest.fit_transform(X_train_balanced, y_train_balanced)
    X_test_selected = selector_kbest.transform(X_test)
    
    # Método 2: RFE con Random Forest
    rfe = RFE(estimator=RandomForestClassifier(random_state=42, n_estimators=50), n_features_to_select=20)
    X_train_rfe = rfe.fit_transform(X_train_balanced, y_train_balanced)
    X_test_rfe = rfe.transform(X_test)
    
    # Grid Search para optimización de hiperparámetros
    print("Optimizando hiperparámetros...")
    
    # Como en el ejercicio 1, Logistic Regression fue el mejor modelo con AUC: 0.6917, 
    # solo optimizamos este modelo para maximizar su rendimiento
    
    # Grid Search para Logistic Regression (único modelo a optimizar)
    lr_param_grid = {
        'C': [0.01, 0.1, 1, 10, 100],
        'penalty': ['l1', 'l2'],
        'solver': ['liblinear', 'saga'],
        'max_iter': [1000, 2000]
    }
    
    lr_grid = GridSearchCV(
        LogisticRegression(random_state=42),
        lr_param_grid,
        cv=3,  # Reducido de 5 a 3 para acelerar la ejecución
        scoring='f1',
        n_jobs=-1
    )
    
    lr_grid.fit(X_train_scaled, y_train_balanced)
    
    # Evaluar modelo optimizado (solo Logistic Regression)
    optimized_models = {
        'LR_Optimized': lr_grid.best_estimator_
    }
    
    optimized_results = {}
    
    for name, model in optimized_models.items():
        print(f"Evaluando {name}...")
        
        y_pred = model.predict(X_test_scaled)
        y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
        
        auc = roc_auc_score(y_test, y_pred_proba)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        
        optimized_results[name] = {
            'model': model,
            'auc': auc,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'probabilities': y_pred_proba,
            'needs_scaling': True
        }
        
        print(f"  AUC: {auc:.4f}, F1: {f1:.4f}")
        print(f"  Mejores parámetros: {lr_grid.best_params_}")
    
    # =============================================================================
    # 6. SELECCIÓN DEL MEJOR MODELO
    # =============================================================================
    
    print("\n5. Seleccionando el mejor modelo...")
    
    # Combinar todos los resultados
    all_results = {}
    all_results.update(ensemble_results)
    all_results.update(optimized_results)
    
    # Seleccionar el mejor modelo por F1 score
    best_model_name = max(all_results.keys(), key=lambda x: all_results[x]['f1'])
    best_model = all_results[best_model_name]['model']
    best_auc = all_results[best_model_name]['auc']
    best_f1 = all_results[best_model_name]['f1']
    best_probabilities = all_results[best_model_name]['probabilities']
    
    print(f"Mejor modelo: {best_model_name}")
    print(f"AUC: {best_auc:.4f}, F1: {best_f1:.4f}")
    
    # =============================================================================
    # 7. ANÁLISIS DE PROBABILIDADES MEDIAS
    # =============================================================================
    
    print("\n6. Analizando probabilidades medias...")
    
    # Probabilidad media real
    prob_real_media = y.mean()
    print(f"Probabilidad media real: {prob_real_media:.4f}")
    
    # Probabilidad media estimada (antes de calibración)
    prob_estimada_media = best_probabilities.mean()
    print(f"Probabilidad media estimada (antes): {prob_estimada_media:.4f}")
    
    # Diferencia
    diferencia = abs(prob_real_media - prob_estimada_media)
    print(f"Diferencia: {diferencia:.4f}")
    
    # =============================================================================
    # 8. CALIBRACIÓN DE PROBABILIDADES
    # =============================================================================
    
    print("\n7. Aplicando calibración de probabilidades...")
    
    # Calibrar el mejor modelo
    calibrated_model = CalibratedClassifierCV(best_model, method='isotonic', cv=3)  # Reducido de 5 a 3 para acelerar
    
    # Determinar si necesita escalado
    needs_scaling = best_model_name in ['Voting_Hard', 'Voting_Soft', 'Stacking']
    
    if needs_scaling:
        calibrated_model.fit(X_train_scaled, y_train_balanced)
        calibrated_probabilities = calibrated_model.predict_proba(X_test_scaled)[:, 1]
    else:
        calibrated_model.fit(X_train_balanced, y_train_balanced)
        calibrated_probabilities = calibrated_model.predict_proba(X_test)[:, 1]
    
    # Probabilidad media estimada (después de calibración)
    prob_estimada_calibrada = calibrated_probabilities.mean()
    print(f"Probabilidad media estimada (después): {prob_estimada_calibrada:.4f}")
    
    # Mejora en la calibración
    mejora_calibracion = abs(prob_real_media - prob_estimada_calibrada)
    print(f"Mejora en calibración: {diferencia - mejora_calibracion:.4f}")
    
    # Brier Score (medida de calibración)
    brier_antes = brier_score_loss(y_test, best_probabilities)
    brier_despues = brier_score_loss(y_test, calibrated_probabilities)
    
    print(f"Brier Score (antes): {brier_antes:.4f}")
    print(f"Brier Score (después): {brier_despues:.4f}")
    print(f"Mejora Brier Score: {brier_antes - brier_despues:.4f}")
    
    # =============================================================================
    # 9. VARIABLE BENEFICIO Y NUEVAS PROPUESTAS
    # =============================================================================
    
    print("\n8. Creando variable beneficio y nuevas propuestas...")
    
    # Crear variable beneficio
    df_clean['beneficio'] = df_clean['prima'] - df_clean['Importe_siniestros']
    
    # Calcular probabilidades para todo el dataset (usando índices correctos)
    # Crear un DataFrame temporal con las probabilidades
    df_temp = df_clean.copy()
    
    if needs_scaling:
        X_full_scaled = scaler.transform(X)
        probabilities = calibrated_model.predict_proba(X_full_scaled)[:, 1]
    else:
        probabilities = calibrated_model.predict_proba(X)[:, 1]
    
    # Crear Series con el índice correcto
    prob_series = pd.Series(probabilities, index=X.index)
    
    # Agregar probabilidades al dataset usando el índice correcto
    df_temp['probabilidad_anulacion'] = prob_series
    df_temp['riesgo_alto'] = (prob_series >= 0.3).astype(int)
    
    # Análisis de beneficio por segmento
    print("\nAnálisis de beneficio por segmento:")
    
    # Segmento 1: Top 5% probabilidad
    top_5_percent = df_temp.nlargest(int(len(df_temp) * 0.05), 'probabilidad_anulacion')
    beneficio_top5 = top_5_percent['beneficio'].mean()
    print(f"Top 5% - Beneficio promedio: {beneficio_top5:.2f}€")
    
    # Segmento 2: Top 10% probabilidad
    top_10_percent = df_temp.nlargest(int(len(df_temp) * 0.10), 'probabilidad_anulacion')
    beneficio_top10 = top_10_percent['beneficio'].mean()
    print(f"Top 10% - Beneficio promedio: {beneficio_top10:.2f}€")
    
    # Segmento 3: Probabilidad > 30%
    riesgo_30 = df_temp[df_temp['probabilidad_anulacion'] > 0.30]
    beneficio_30 = riesgo_30['beneficio'].mean()
    print(f"Probabilidad > 30% - Beneficio promedio: {beneficio_30:.2f}€")
    
    # =============================================================================
    # 10. NUEVAS PROPUESTAS DE INCENTIVOS
    # =============================================================================
    
    print("\n9. Generando nuevas propuestas de incentivos...")
    
    # Función para calcular ROI con beneficio
    def calcular_roi_beneficio(clientes_objetivo, tasa_anulacion_esperada, beneficio_promedio, incentivo_por_cliente):
        inversion_total = clientes_objetivo * incentivo_por_cliente
        clientes_retenidos = clientes_objetivo * tasa_anulacion_esperada
        beneficio_perdido = clientes_retenidos * beneficio_promedio
        roi = (beneficio_perdido - inversion_total) / inversion_total * 100
        return inversion_total, clientes_retenidos, beneficio_perdido, roi
    
    # Propuesta 1: Top 5% con incentivo variable
    incentivo_top5 = min(50, beneficio_top5 * 0.1)  # 10% del beneficio promedio
    inv1, ret1, benef1, roi1 = calcular_roi_beneficio(
        len(top_5_percent), 
        top_5_percent['anula'].mean(), 
        beneficio_top5, 
        incentivo_top5
    )
    
    print(f"\nPropuesta 1 - Top 5% (incentivo variable):")
    print(f"  - Clientes: {len(top_5_percent)}")
    print(f"  - Incentivo por cliente: {incentivo_top5:.2f}€")
    print(f"  - Inversión total: {inv1:,.0f}€")
    print(f"  - Clientes retenidos: {ret1:.0f}")
    print(f"  - Beneficio preservado: {benef1:,.0f}€")
    print(f"  - ROI: {roi1:.1f}%")
    
    # Propuesta 2: Top 10% con incentivo escalonado
    incentivo_top10 = min(40, beneficio_top10 * 0.08)  # 8% del beneficio promedio
    inv2, ret2, benef2, roi2 = calcular_roi_beneficio(
        len(top_10_percent), 
        top_10_percent['anula'].mean(), 
        beneficio_top10, 
        incentivo_top10
    )
    
    print(f"\nPropuesta 2 - Top 10% (incentivo escalonado):")
    print(f"  - Clientes: {len(top_10_percent)}")
    print(f"  - Incentivo por cliente: {incentivo_top10:.2f}€")
    print(f"  - Inversión total: {inv2:,.0f}€")
    print(f"  - Clientes retenidos: {ret2:.0f}")
    print(f"  - Beneficio preservado: {benef2:,.0f}€")
    print(f"  - ROI: {roi2:.1f}%")
    
    # Propuesta 3: Segmentación por beneficio
    # Clientes de alto riesgo con alto beneficio
    alto_riesgo_alto_beneficio = df_temp[
        (df_temp['probabilidad_anulacion'] > 0.30) & 
        (df_temp['beneficio'] > df_temp['beneficio'].quantile(0.7))
    ]
    
    if len(alto_riesgo_alto_beneficio) > 0:
        beneficio_ar_ab = alto_riesgo_alto_beneficio['beneficio'].mean()
        incentivo_ar_ab = min(60, beneficio_ar_ab * 0.12)  # 12% del beneficio promedio
        
        inv3, ret3, benef3, roi3 = calcular_roi_beneficio(
            len(alto_riesgo_alto_beneficio), 
            alto_riesgo_alto_beneficio['anula'].mean(), 
            beneficio_ar_ab, 
            incentivo_ar_ab
        )
        
        print(f"\nPropuesta 3 - Alto riesgo + Alto beneficio:")
        print(f"  - Clientes: {len(alto_riesgo_alto_beneficio)}")
        print(f"  - Incentivo por cliente: {incentivo_ar_ab:.2f}€")
        print(f"  - Inversión total: {inv3:,.0f}€")
        print(f"  - Clientes retenidos: {ret3:.0f}")
        print(f"  - Beneficio preservado: {benef3:,.0f}€")
        print(f"  - ROI: {roi3:.1f}%")
    
    # =============================================================================
    # 11. COMPARACIÓN DE RESULTADOS
    # =============================================================================
    
    print("\n10. Comparación de resultados...")
    
    print(f"\nCOMPARACIÓN CON MODELO BASE (EJERCICIO 1):")
    print(f"- Modelo base (LR simple): AUC={base_auc:.4f}, F1={base_f1:.4f}")
    print(f"- Mejor modelo mejorado: {best_model_name}")
    print(f"- Mejor modelo mejorado: AUC={best_auc:.4f}, F1={best_f1:.4f}")
    
    # Calcular mejoras
    auc_improvement = best_auc - base_auc
    f1_improvement = best_f1 - base_f1
    
    print(f"\nMEJORAS OBTENIDAS:")
    print(f"- Mejora en AUC: {auc_improvement:+.4f} ({auc_improvement/base_auc*100:+.2f}%)")
    print(f"- Mejora en F1: {f1_improvement:+.4f} ({f1_improvement/base_f1*100:+.2f}%)")
    
    print(f"\nMejoras implementadas:")
    print(f"- Mejor técnica de balanceo: {best_balance}")
    print(f"- Mejor modelo: {best_model_name}")
    print(f"- AUC mejorado: {best_auc:.4f}")
    print(f"- F1 Score mejorado: {best_f1:.4f}")
    print(f"- Calibración de probabilidades aplicada")
    print(f"- Variable beneficio integrada en las propuestas")
    
    # =============================================================================
    # CONCLUSIONES
    # =============================================================================
    
    print("\n" + "="*80)
    print("ANÁLISIS MEJORADO COMPLETADO")
    print("="*80)
    
    print(f"""
CONCLUSIONES PRINCIPALES:

1. MEJORAS EN EL MODELO:
   - Técnica de balanceo óptima: {best_balance}
   - Modelo final: {best_model_name}
   - AUC: {best_auc:.4f}
   - F1 Score: {best_f1:.4f}

2. CALIBRACIÓN DE PROBABILIDADES:
   - Probabilidad real: {prob_real_media:.4f}
   - Probabilidad estimada (antes): {prob_estimada_media:.4f}
   - Probabilidad estimada (después): {prob_estimada_calibrada:.4f}
   - Mejora en calibración: {diferencia - mejora_calibracion:.4f}

3. NUEVAS PROPUESTAS CON BENEFICIO:
   - Incentivos variables basados en beneficio del cliente
   - Segmentación por riesgo y beneficio
   - ROI optimizado considerando beneficio preservado

4. RECOMENDACIONES:
   - Implementar el modelo {best_model_name} con calibración
   - Aplicar incentivos variables según beneficio del cliente
   - Monitorear ROI de las campañas implementadas
   - Recalibrar el modelo periódicamente
    """)
    
    return df_temp, all_results, calibrated_model, best_model_name

if __name__ == "__main__":
    df_resultado, results, best_model, model_name = main()
