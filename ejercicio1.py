#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Ejercicio 1: Análisis de Fuga de Clientes - Seguros de Autos
============================================================

Este ejercicio realiza un análisis completo para identificar los factores que afectan
la fuga de clientes en seguros de autos y propone estrategias de retención.

Proceso completo de Data Science:
- Exploración y limpieza de datos
- Ingeniería de características
- Modelización con múltiples algoritmos
- Evaluación y selección del mejor modelo
- Análisis de rentabilidad y propuestas de negocio
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import  roc_auc_score, roc_curve, precision_score, recall_score, f1_score
import warnings
warnings.filterwarnings('ignore')

# Configuración de pandas para mejor visualización
pd.set_option('display.max_columns', None)
pd.set_option('display.width', None)
pd.set_option('display.max_colwidth', None)

def main():
    print("="*80)
    print("EJERCICIO 1: ANALISIS DE FUGA DE CLIENTES - SEGUROS DE AUTOS")
    print("="*80)
    
    # =============================================================================
    # 1. CARGA Y EXPLORACIÓN INICIAL DE DATOS
    # =============================================================================
    
    print("\n1. Cargando y explorando los datos...")
    
    # Cargar datos principales
    df = pd.read_csv('BBDD_anulaciones.tab', sep='\t', encoding='latin-1')
    print(f"Datos principales cargados: {df.shape[0]} filas, {df.shape[1]} columnas")
    
    # Cargar datos sociodemográficos adicionales
    try:
        df_extra = pd.read_csv('BBDD_extra.tab', sep='\t', encoding='latin-1')
        print(f"Datos sociodemográficos cargados: {df_extra.shape[0]} filas, {df_extra.shape[1]} columnas")
    except:
        print("No se encontraron datos sociodemográficos adicionales")
        df_extra = None
    
    # Información básica del dataset
    print(f"\nInformación del dataset:")
    print(f"- Variables: {df.shape[1]}")
    print(f"- Observaciones: {df.shape[0]:,}")
    print(f"- Variable objetivo 'anula': {df['anula'].sum()} anulaciones ({df['anula'].mean()*100:.2f}%)")
    
    # =============================================================================
    # 2. ANÁLISIS EXPLORATORIO DE DATOS (EDA)
    # =============================================================================
    
    print("\n2. Realizando análisis exploratorio...")
    
    # Análisis de valores faltantes
    missing_data = df.isnull().sum()
    missing_percent = (missing_data / len(df)) * 100
    missing_df = pd.DataFrame({
        'Valores_Faltantes': missing_data,
        'Porcentaje': missing_percent
    }).sort_values('Porcentaje', ascending=False)
    
    print(f"Variables con valores faltantes: {len(missing_df[missing_df['Valores_Faltantes'] > 0])}")
    
    # Identificar variables numéricas y categóricas
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
    
    print(f"Variables numéricas: {len(numeric_cols)}")
    print(f"Variables categóricas: {len(categorical_cols)}")
    
    # =============================================================================
    # 3. DATA WRANGLING Y LIMPIEZA
    # =============================================================================
    
    print("\n3. Limpiando y preparando los datos...")
    
    # Crear copia para procesamiento
    df_clean = df.copy()
    
    # Manejar valores faltantes
    # Para variables numéricas, usar la mediana
    for col in numeric_cols:
        if df_clean[col].isnull().sum() > 0:
            median_val = df_clean[col].median()
            df_clean[col].fillna(median_val, inplace=True)
    
    # Para variables categóricas, usar la moda
    for col in categorical_cols:
        if df_clean[col].isnull().sum() > 0:
            mode_val = df_clean[col].mode().iloc[0] if not df_clean[col].mode().empty else 'Unknown'
            df_clean[col].fillna(mode_val, inplace=True)
    
    # Elimino la columna VC xq está completamente vacía
    if 'VC' in df_clean.columns:
        df_clean = df_clean.drop(columns=['VC'])
        print("Columna VC eliminada (completamente vacía)")
    
    # Al ejecutar luego el modelo he visto que habia lineas con edad de 125, desde que la persona más anciana
    # del planeta tiene 116 años... o mienten, o son datos erróneos
    if 'edad_cliente' in df_clean.columns:
        # Identificar edades erróneas (mayores a 100 años)
        edades_erroneas = df_clean[df_clean['edad_cliente'] > 100]
        if len(edades_erroneas) > 0:
            print(f"Detectadas {len(edades_erroneas)} edades erróneas (mayores a 100 años)")
            # Corregir con la mediana de edades válidas
            edad_mediana = df_clean[df_clean['edad_cliente'] <= 100]['edad_cliente'].median()
            df_clean.loc[df_clean['edad_cliente'] > 100, 'edad_cliente'] = edad_mediana
            print(f"Edades erróneas corregidas con la mediana: {edad_mediana:.1f} años")
    
    print(f"Valores faltantes después de la limpieza: {df_clean.isnull().sum().sum()}")
    
    # =============================================================================
    # 4. INGENIERÍA DE VARIABLES
    # =============================================================================
    
    print("\n4. Creando variables derivadas...")
    
    # Variables derivadas para mejorar el modelo
    # Ratio entre importe de siniestros y prima
    df_clean['ratio_siniestros_prima'] = np.where(
        df_clean['prima'] > 0, 
        df_clean['Importe_siniestros'] / df_clean['prima'], 
        0
    )
    
    # Clasificación por edad
    df_clean['grupo_edad'] = pd.cut(df_clean['edad_cliente'], 
                                   bins=[0, 25, 35, 50, 100], 
                                   labels=['1', '2', '3', '4'],
                                    include_lowest=True)
    
    # Clasificación por prima
    df_clean['grupo_prima'] = pd.cut(df_clean['prima'], 
                                    bins=[0, 200, 400, 600, 10000], 
                                    labels=['1', '2', '3', '4'],
                                    include_lowest=True)
    
    # Clasificación por antigüedad
    df_clean['grupo_antiguedad'] = pd.cut(df_clean['antig_cliente'], 
                                         bins=[0, 1, 5, 10, 100], 
                                         labels=['1', '2', '3', '4'],
                                         include_lowest=True)
    
    # Variable binaria para siniestros
    df_clean['tiene_siniestros'] = (df_clean['siniestros_ultimo_anyo'] > 0).astype(int)
    
    # Variable binaria para múltiples pólizas
    df_clean['multiples_polizas'] = (df_clean['Polizas_AUTO'] > 1).astype(int)
    
    # OJO, aquí creo variable de riesgo unificada basada en múltiples factores que pueden tener sentido para mi para negocio,
    # luego lo hago más científico basado en correlaciones
    risk_factors = ['prima', 'Importe_siniestros', 'siniestros_ultimo_anyo', 'antig_cliente']
    risk_score = np.zeros(len(df))

    for factor in risk_factors:
        if factor in df.columns:
            # Normalizar y sumar al score de riesgo
            normalized_factor = (df[factor] - df[factor].min()) / (df[factor].max() - df[factor].min())
            risk_score += normalized_factor

    df['risk_score'] = risk_score

    print("Variables derivadas creadas exitosamente")
    
    # =============================================================================
    # 5. ANÁLISIS DE CORRELACIONES Y FACTORES DE RIESGO
    # =============================================================================
    
    print("\n5. Analizando correlaciones y factores de riesgo...")
    
    # Análisis de correlación con la variable objetivo
    numeric_features = df.select_dtypes(include=[np.number]).columns
    correlations = df[numeric_features].corr()['anula'].abs().sort_values(ascending=False)

    # Obtener top 5 variables más correlacionadas
    top_5_correlated = correlations.head(6)[1:6]  # Excluir 'anula'
    print("Top 5 variables más correlacionadas:")
    print(top_5_correlated)

    # Crear otro risk_score con las top 5 variables más correlacionadas
    risk_factors_scientific= top_5_correlated.index.tolist()
    risk_score_scientific = np.zeros(len(df))

    for factor in risk_factors_scientific:
        if factor in df.columns:
            normalized_factor = (df[factor] - df[factor].min()) / (df[factor].max() - df[factor].min())
            risk_score_scientific += normalized_factor

    df['risk_score_scientific'] = risk_score_scientific
    # =============================================================================
    # 6. PREPARACIÓN DE DATOS PARA MODELIZACIÓN
    # =============================================================================
    
    print("\n6. Preparando datos para modelización...")
    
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
    
    print(f"Variables predictoras: {X.shape[1]}")
    print(f"Observaciones finales: {X.shape[0]}")
    print(f"Distribución de clases: {dict(y.value_counts())}")
    
    # División en train/test
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    print(f"Conjunto de entrenamiento: {X_train.shape}")
    print(f"Conjunto de prueba: {X_test.shape}")
    
    # =============================================================================
    # 7. ESCALADO DE VARIABLES
    # =============================================================================
    
    print("\n7. Aplicando escalado de variables...")
    
    # Escalado estándar para algoritmos que lo requieren
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print("Escalado aplicado exitosamente")
    
    # =============================================================================
    # 8. MODELIZACIÓN
    # =============================================================================
    
    print("\n8. Entrenando y evaluando modelos...")
    
    # Modelos a probar
    # dejo comentado el SVM porque tarda mucho en entrenar, da buen resultado, pero no el mejor en este caso
    models = {
        'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
        'Random Forest': RandomForestClassifier(random_state=42, n_estimators=100),
        'Gradient Boosting': GradientBoostingClassifier(random_state=42, n_estimators=100),
        'SVM': SVC(random_state=42, probability=True),
        'Naive Bayes': GaussianNB()
    }
    
    # Evaluación de modelos
    results = {}
    
    for name, model in models.items():
        print(f"Entrenando {name}...")
        
        try:
            # Determinar si necesita escalado
            needs_scaling = name in ['Logistic Regression']
            
            if needs_scaling:
                model.fit(X_train_scaled, y_train)
                y_pred = model.predict(X_test_scaled)
                y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
            else:
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)
                y_pred_proba = model.predict_proba(X_test)[:, 1]
            
            # Métricas
            auc_score = roc_auc_score(y_test, y_pred_proba)
            precision = precision_score(y_test, y_pred)
            recall = recall_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred)
            
            results[name] = {
                'model': model,
                'auc': auc_score,
                'precision': precision,
                'recall': recall,
                'f1': f1,
                'predictions': y_pred,
                'probabilities': y_pred_proba,
                'needs_scaling': needs_scaling
            }
            
            print(f"  AUC: {auc_score:.4f}, F1: {f1:.4f}")
            
        except Exception as e:
            print(f"  Error: {str(e)}")
            continue
    
    # Selección del mejor modelo
    if results:
        best_model_name = max(results.keys(), key=lambda x: results[x]['auc'])
        best_model = results[best_model_name]['model']
        best_auc = results[best_model_name]['auc']
        best_needs_scaling = results[best_model_name]['needs_scaling']
        
        print(f"\nMejor modelo: {best_model_name} (AUC: {best_auc:.4f})")
    else:
        print("Error: No se pudo entrenar ningún modelo")
        return
    
    # =============================================================================
    # 9. ANÁLISIS DE IMPORTANCIA DE CARACTERÍSTICAS
    # =============================================================================
    
    print("\n9. Analizando importancia de características...")
    
    # Obtener importancia de características del mejor modelo
    if hasattr(best_model, 'feature_importances_'):
        # Modelos con importancia de características
        feature_importance = best_model.feature_importances_
        feature_names = X.columns
        
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': feature_importance
        }).sort_values('importance', ascending=False)
        
        print(f"Top 5 características más importantes según {best_model_name}:")
        for i, (_, row) in enumerate(importance_df.head(5).iterrows(), 1):
            print(f"  {i}. {row['feature']}: {row['importance']:.4f}")
        
        top3_features = importance_df.head(3)['feature'].tolist()
        
    elif hasattr(best_model, 'coef_'):
        # Modelos con coeficientes
        feature_importance = np.abs(best_model.coef_[0])
        feature_names = X.columns
        
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': feature_importance
        }).sort_values('importance', ascending=False)
        
        print(f"Top 5 características más importantes según {best_model_name} (coeficientes):")
        for i, (_, row) in enumerate(importance_df.head(5).iterrows(), 1):
            print(f"  {i}. {row['feature']}: {row['importance']:.4f}")
        
        top3_features = importance_df.head(3)['feature'].tolist()
        
    else:
        # Usar correlaciones como alternativa
        print(f"El modelo {best_model_name} no proporciona importancia directa")
        print("Usando análisis de correlación como alternativa...")
        
        correlation_with_target = df_clean[numeric_cols + ['anula']].corr()['anula'].abs().sort_values(ascending=False)
        top_correlations = correlation_with_target.drop('anula').head(5)
        
        print("Top 5 variables más correlacionadas con churn:")
        for i, (var, corr) in enumerate(top_correlations.items(), 1):
            print(f"  {i}. {var}: {corr:.4f}")
        
        top3_features = top_correlations.head(3).index.tolist()
    
    # =============================================================================
    # 10. DEFINICIÓN DE PUNTO DE CORTE ÓPTIMO
    # =============================================================================
    
    print("\n10. Calculando punto de corte óptimo...")
    
    # El punto de corte es el umbral de probabilidad que decide si un cliente
    # se clasifica como 'alto riesgo' o 'bajo riesgo' de cancelar su póliza.
    # Se busca el punto que maximiza la diferencia entre sensibilidad y falsos positivos
    
    y_pred_proba = results[best_model_name]['probabilities']
    fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba)
    
    # Encontrar el punto óptimo
    optimal_idx = np.argmax(tpr - fpr)
    optimal_threshold = thresholds[optimal_idx]
    
    print(f"Punto de corte óptimo: {optimal_threshold:.4f}")
    print(f"Clientes con probabilidad >= {optimal_threshold:.1%} se consideran de alto riesgo")
    
    # Aplicar el punto de corte
    y_pred_optimal = (y_pred_proba >= optimal_threshold).astype(int)
    
    # Métricas con punto de corte óptimo
    precision_opt = precision_score(y_test, y_pred_optimal)
    recall_opt = recall_score(y_test, y_pred_optimal)
    f1_opt = f1_score(y_test, y_pred_optimal)
    
    print(f"Rendimiento: Precision={precision_opt:.3f}, Recall={recall_opt:.3f}, F1={f1_opt:.3f}")
    
    # =============================================================================
    # 11. ANÁLISIS DE RENTABILIDAD DE CAMPAÑAS
    # =============================================================================
    
    print("\n11. Analizando rentabilidad de campañas...")
    
    # Calcular probabilidades para  el dataset
    if best_needs_scaling:
        X_full_scaled = scaler.transform(X)
        probabilities = best_model.predict_proba(X_full_scaled)[:, 1]
    else:
        probabilities = best_model.predict_proba(X)[:, 1]
    
    # Agregar probabilidades al dataset
    df_clean['probabilidad_anulacion'] = probabilities
    df_clean['riesgo_alto'] = (probabilities >= optimal_threshold).astype(int)
    
    # Análisis de clientes de alto riesgo
    clientes_alto_riesgo = df_clean[df_clean['riesgo_alto'] == 1]
    print(f"Clientes de alto riesgo identificados: {len(clientes_alto_riesgo)}")
    print(f"Porcentaje de clientes de alto riesgo: {len(clientes_alto_riesgo)/len(df_clean)*100:.2f}%")
    
    # Propuestas de campaña
    print("\nPropuestas de campaña:")
    
    # Propuesta 1: Solo clientes de muy alto riesgo (top 5%)
    top_5_percent = df_clean.nlargest(int(len(df_clean) * 0.05), 'probabilidad_anulacion')
    print(f"\nPropuesta 1 - Top 5% (muy alto riesgo):")
    print(f"- Clientes objetivo: {len(top_5_percent)}")
    print(f"- Gasto en incentivos: {len(top_5_percent) * 50:,} euros")
    print(f"- Tasa de anulacion esperada: {top_5_percent['anula'].mean()*100:.2f}%")

    # Propuesta 2: Clientes de alto riesgo (top 10%)
    top_10_percent = df_clean.nlargest(int(len(df_clean) * 0.10), 'probabilidad_anulacion')
    print(f"\nPropuesta 2 - Top 10% (alto riesgo):")
    print(f"- Clientes objetivo: {len(top_10_percent)}")
    print(f"- Gasto en incentivos: {len(top_10_percent) * 50:,} euros")
    print(f"- Tasa de anulacion esperada: {top_10_percent['anula'].mean()*100:.2f}%")

    # Propuesta 3: Clientes con probabilidad > 30%
    riesgo_30 = df_clean[df_clean['probabilidad_anulacion'] > 0.30]
    print(f"\nPropuesta 3 - Probabilidad > 30%:")
    print(f"- Clientes objetivo: {len(riesgo_30)}")
    print(f"- Gasto en incentivos: {len(riesgo_30) * 50:,} euros")
    print(f"- Tasa de anulacion esperada: {riesgo_30['anula'].mean()*100:.2f}%")

    # =============================================================================
    # 12. PERFILES DE RIESGO
    # =============================================================================
    
    print("\n12. Analizando perfiles de riesgo...")
    
    # Perfil de mayor riesgo (top 1%)
    mayor_riesgo = df_clean.nlargest(int(len(df_clean) * 0.01), 'probabilidad_anulacion')
    print(f"\nPerfil de mayor riesgo (Top 1% - n={len(mayor_riesgo)}):")
    print(f"- Edad promedio: {mayor_riesgo['edad_cliente'].mean():.1f} años")
    print(f"- Prima promedio: {mayor_riesgo['prima'].mean():.2f} euros")
    print(f"- Antigüedad promedio: {mayor_riesgo['antig_cliente'].mean():.1f} años")
    print(f"- Tasa de siniestros: {mayor_riesgo['tiene_siniestros'].mean()*100:.1f}%")
    print(f"- Probabilidad promedio: {mayor_riesgo['probabilidad_anulacion'].mean():.3f}")
    
    # Perfil de menor riesgo (bottom 1%)
    menor_riesgo = df_clean.nsmallest(int(len(df_clean) * 0.01), 'probabilidad_anulacion')
    print(f"\nPerfil de menor riesgo (Bottom 1% - n={len(menor_riesgo)}):")
    print(f"- Edad promedio: {menor_riesgo['edad_cliente'].mean():.1f} años")
    print(f"- Prima promedio: {menor_riesgo['prima'].mean():.2f} euros")
    print(f"- Antigüedad promedio: {menor_riesgo['antig_cliente'].mean():.1f} años")
    print(f"- Tasa de siniestros: {menor_riesgo['tiene_siniestros'].mean()*100:.1f}%")
    print(f"- Probabilidad promedio: {menor_riesgo['probabilidad_anulacion'].mean():.3f}")
    
    # Comparación estadística
    print(f"\nComparación estadística:")
    print(f"- Diferencia en edad: {abs(mayor_riesgo['edad_cliente'].mean() - menor_riesgo['edad_cliente'].mean()):.1f} años")
    print(f"- Diferencia en prima: {abs(mayor_riesgo['prima'].mean() - menor_riesgo['prima'].mean()):.2f} euros")
    print(f"- Diferencia en antigüedad: {abs(mayor_riesgo['antig_cliente'].mean() - menor_riesgo['antig_cliente'].mean()):.1f} años")
    print(f"- Diferencia en tasa siniestros: {abs(mayor_riesgo['tiene_siniestros'].mean() - menor_riesgo['tiene_siniestros'].mean())*100:.1f}%")
    
    # =============================================================================
    # 13. ANÁLISIS DE RENTABILIDAD DETALLADO
    # =============================================================================
    
    print("\n13. Calculando rentabilidad detallada...")
    
    # Función para calcular ROI
    def calcular_roi(clientes_objetivo, tasa_anulacion_esperada, incentivo_por_cliente=50, prima_promedio=5000):
        inversion_total = clientes_objetivo * incentivo_por_cliente
        clientes_retenidos = clientes_objetivo * tasa_anulacion_esperada
        ahorro_estimado = clientes_retenidos * prima_promedio
        roi = (ahorro_estimado - inversion_total) / inversion_total * 100
        return inversion_total, clientes_retenidos, ahorro_estimado, roi
    
    # Calcular ROI para cada propuesta
    inv1, ret1, ahorro1, roi1 = calcular_roi(len(top_5_percent), top_5_percent['anula'].mean())
    print(f"\nPropuesta 1 (Top 5%):")
    print(f"  - Inversión: {inv1:,}€")
    print(f"  - Clientes retenidos estimados: {ret1:.0f}")
    print(f"  - Ahorro estimado: {ahorro1:,.0f}€")
    print(f"  - ROI: {roi1:.1f}%")
    
    inv2, ret2, ahorro2, roi2 = calcular_roi(len(top_10_percent), top_10_percent['anula'].mean())
    print(f"\nPropuesta 2 (Top 10%):")
    print(f"  - Inversión: {inv2:,}€")
    print(f"  - Clientes retenidos estimados: {ret2:.0f}")
    print(f"  - Ahorro estimado: {ahorro2:,.0f}€")
    print(f"  - ROI: {roi2:.1f}%")
    
    inv3, ret3, ahorro3, roi3 = calcular_roi(len(riesgo_30), riesgo_30['anula'].mean())
    print(f"\nPropuesta 3 (Probabilidad > 30%):")
    print(f"  - Inversión: {inv3:,}€")
    print(f"  - Clientes retenidos estimados: {ret3:.0f}")
    print(f"  - Ahorro estimado: {ahorro3:,.0f}€")
    print(f"  - ROI: {roi3:.1f}%")
    
    # =============================================================================
    # CONCLUSIONES Y RECOMENDACIONES
    # =============================================================================
    
    """
    CONCLUSIONES PRINCIPALES:
    
    1. CALIDAD DE DATOS:
       - Se identificaron problemas significativos en la calidad de los datos:
         * Columna VC completamente vacía (100% valores faltantes)
         * Edades erróneas detectadas (algunas superiores a 125 años)
         * 30% de valores faltantes en CV_coche
         * 14% de valores faltantes en pvp_vehiculo
    
    2. RENDIMIENTO DEL MODELO:
       - El mejor modelo es Logistic Regression con un  (AUC: 0.6917)
       - Las características más importantes son:   
                1. pvp_vehiculo: 0.6769,  2. Polizas_AUTO: 0.4095.  3. grupo_antiguedad: 0.2434
                4. grupo_prima: 0.1979,   5. antig_cliente: 0.1182
       - El punto de corte óptimo es 0.0177
                es decir, clientes con probabilidad >= 1.8% se consideran de alto riesgo
       - Se identificaron 15637 clientes de alto riesgo, lo que representa un 31.27%
    
    3. ANÁLISIS DE PERFILES:
       - Los perfiles de mayor y menor riesgo son notablemente similares
       - Esto indica limitaciones en la capacidad predictiva del modelo
       - Las diferencias estadísticas son mínimas entre grupos extremos
    
    4. FACTORES LIMITANTES:
       - Baja tasa de anulaciones (2%) limita la variabilidad
       - Correlaciones débiles (<0.16) entre variables y churn
       - Falta de variables clave como satisfacción del cliente, historial de quejas
       - Ausencia de datos sobre competencia en la zona o cambios personales
    
    RECOMENDACIONES:
    
    1. MEJORA DE DATOS:
       - Implementar validación de datos en tiempo real
       - Corregir edades erróneas en el sistema de origen
       - Eliminar o redefinir la columna VC si no aporta valor
    
    2. ESTRATEGIA DE RETENCIÓN:
       - Implementar campaña dirigida a clientes con probabilidad > {optimal_threshold:.2f}
       - Enfocar esfuerzos en las características identificadas como más importantes
       - Considerar diferentes incentivos según el nivel de riesgo del cliente
    
    3. MEJORA DEL MODELO:
       - Incorporar variables adicionales como satisfacción del cliente
       - Incluir datos sobre competencia y cambios en la situación personal
       - Implementar modelos de ensemble para mejorar la capacidad predictiva
    
    4. MONITOREO CONTINUO:
       - Establecer métricas de seguimiento por segmento
       - Monitorear ROI de campañas de retención
       - Evaluar efectividad por canal de comunicación
       - Medir score de satisfacción post-incentivo
    
    5. SEGUIMIENTO:
       - Tasa de anulación por segmento
       - ROI de campañas de retención
       - Efectividad por canal
       - Score de satisfacción post-incentivo
    """
    
    print("\n" + "="*80)
    print("ANÁLISIS COMPLETADO EXITOSAMENTE")
    print("="*80)
    
    return df_clean, results, best_model, optimal_threshold

if __name__ == "__main__":
    df_resultado, results, best_model, threshold = main()
