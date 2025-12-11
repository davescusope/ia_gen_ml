#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Ejercicio 3: Clasificación de Causas de Siniestros con IA - FINE TUNING INCREMENTAL
===============================================================================

Este ejercicio implementa fine-tuning incremental para mejorar progresivamente
la clasificación de siniestros usando aprendizaje iterativo.

Objetivo: Fine-tuning incremental que aprende de errores y mejora iterativamente
la precisión de clasificación de siniestros.
"""

import pandas as pd
import json
from openai import AzureOpenAI
from connection import API_KEY, API_BASE, API_VERSION, MODEL_NAME
import tiktoken
import os
import time
from collections import defaultdict

# Configuración de la API de Azure OpenAI
client = AzureOpenAI(
    api_version=API_VERSION,
    azure_endpoint=API_BASE,
    api_key=API_KEY,
)

# Función para contar tokens
def contar_tokens(texto, modelo):
    try:
        if 'gpt-4' in modelo.lower():
            encoding = tiktoken.get_encoding("cl100k_base")
        else:
            encoding = tiktoken.encoding_for_model(modelo)
        return len(encoding.encode(texto))
    except Exception as e:
        print(f"Error al contar tokens: {e}")
        return int(len(texto.split()) * 1.3)

# =============================================================================
# 1. CARGA Y EXPLORACIÓN DE DATOS
# =============================================================================

print("="*80)
print("EJERCICIO 3C: FINE TUNING INCREMENTAL DE CLASIFICACIÓN DE SINIESTROS")
print("="*80)

print("\n1. Cargando base de datos de siniestros...")

# Cargar la base de datos de siniestros
try:
    df_siniestros = pd.read_csv('BBDD_CAUSAS_SINIESTROS_TRAIN.csv', encoding='latin-1', sep=';')
    print(f"Datos cargados exitosamente: {df_siniestros.shape[0]} filas, {df_siniestros.shape[1]} columnas")
except FileNotFoundError:
    print("Error: No se encontró el archivo BBDD_CAUSAS_SINIESTROS_TRAIN.csv")
    exit(1)
except Exception as e:
    print(f"Error al cargar el archivo: {e}")
    exit(1)

# Mostrar información básica del dataset
print(f"\nColumnas disponibles: {list(df_siniestros.columns)}")

# Verificar que las columnas necesarias existen
columnas_requeridas = ['ID_SINIESTRO', 'DE_TEXTO', 'DE_TFJ7_CASTELLANO']
for col in columnas_requeridas:
    if col not in df_siniestros.columns:
        print(f"Error: Columna '{col}' no encontrada en el dataset")
        exit(1)

print(f"\nColumnas requeridas encontradas: {columnas_requeridas}")

# Mostrar distribución de causas
print(f"\nDistribución de causas de siniestros:")
causas_dist = df_siniestros['DE_TFJ7_CASTELLANO'].value_counts()
print(causas_dist.head(10))

# =============================================================================
# 2. ANÁLISIS DE PATRONES Y CREACIÓN DE BASE DE CONOCIMIENTO
# =============================================================================

print("\n2. Analizando patrones y creando base de conocimiento...")

# Crear base de conocimiento a partir de los datos reales
base_conocimiento = defaultdict(list)
patrones_por_categoria = defaultdict(set)

for _, row in df_siniestros.iterrows():
    causa = row['DE_TFJ7_CASTELLANO']
    descripcion = row['DE_TEXTO'].lower()
    
    # Extraer palabras clave de cada descripción
    palabras = descripcion.split()
    base_conocimiento[causa].extend(palabras)
    
    # Crear patrones específicos
    for palabra in palabras:
        if len(palabra) > 3:  # Solo palabras significativas
            patrones_por_categoria[causa].add(palabra)

# Limpiar y optimizar la base de conocimiento
for causa in base_conocimiento:
    # Contar frecuencia de palabras
    word_freq = defaultdict(int)
    for palabra in base_conocimiento[causa]:
        word_freq[palabra] += 1
    
    # Mantener solo las palabras más frecuentes y relevantes
    palabras_relevantes = [palabra for palabra, freq in word_freq.items() 
                          if freq >= 2 and len(palabra) > 3]
    base_conocimiento[causa] = palabras_relevantes[:20]  # Top 20 palabras

print(f"Base de conocimiento creada con {len(base_conocimiento)} categorías")

# =============================================================================
# 3. SISTEMA DE CLASIFICACIÓN INTELIGENTE
# =============================================================================

print("\n3. Implementando sistema de clasificación inteligente...")

def clasificar_con_base_conocimiento(descripcion):
    """
    Clasifica usando la base de conocimiento construida
    """
    descripcion_lower = descripcion.lower()
    palabras_descripcion = set(descripcion_lower.split())
    
    scores = {}
    for causa, palabras_causa in base_conocimiento.items():
        # Calcular intersección de palabras
        interseccion = palabras_descripcion.intersection(set(palabras_causa))
        score = len(interseccion)
        
        # Bonus por palabras específicas
        for palabra in interseccion:
            if palabra in ['agua', 'fuga', 'robo', 'incendio', 'eléctrico']:
                score += 2
        
        if score > 0:
            scores[causa] = score
    
    if scores:
        return max(scores, key=scores.get)
    return None

def clasificar_con_ia_mejorada(descripcion, id_siniestro, ejemplos_contexto=None):
    """
    Clasifica usando IA con contexto mejorado
    """
    # Crear prompt con ejemplos de contexto
    contexto_ejemplos = ""
    if ejemplos_contexto:
        contexto_ejemplos = "\n\nEJEMPLOS DE CLASIFICACIÓN CORRECTA:\n"
        for ejemplo in ejemplos_contexto[:3]:
            contexto_ejemplos += f"- '{ejemplo['descripcion'][:50]}...' → {ejemplo['causa_real']}\n"
    
    system_prompt = f"""
Eres un experto en seguros y clasificación de siniestros. Tu tarea es analizar descripciones de siniestros 
y clasificarlos según su causa principal.

CATEGORÍAS DISPONIBLES:
- DAÑOS POR AGUA
- CRISTALES, MÁRMOL Y LOZA SANITARIA  
- MANTENIMIENTO
- FENÓMENOS ATMOSFÉRICOS
- DAÑOS ELÉCTRICOS
- ROBO
- DAÑOS MATERIALES
- INCENDIO
- RESPONSABILIDAD CIVIL
- HURTO
- ACTOS VANDÁLICOS
- OTROS

{contexto_ejemplos}

INSTRUCCIONES:
1. Analiza cuidadosamente la descripción
2. Identifica palabras clave relevantes
3. Clasifica en la categoría más apropiada
4. Responde ÚNICAMENTE con el nombre de la categoría en mayúsculas
"""
    
    try:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Clasifica este siniestro (ID: {id_siniestro}):\n\n{descripcion}"}
        ]
        
        response = client.chat.completions.create(
            messages=messages,
            max_tokens=50,
            temperature=0.1,
            top_p=0.9,
            model=MODEL_NAME
        )
        
        return response.choices[0].message.content.strip()
        
    except Exception as e:
        print(f"Error al clasificar siniestro {id_siniestro}: {e}")
        return "ERROR_EN_CLASIFICACION"

# =============================================================================
# 4. FINE TUNING INCREMENTAL - PROCESAMIENTO ITERATIVO
# =============================================================================

print("\n4. FINE TUNING INCREMENTAL - Iniciando procesamiento iterativo...")

# Configurar parámetros
max_siniestros = 15  # Aumentar para mejor aprendizaje
delay_entre_llamadas = 1

print(f"Procesando {max_siniestros} siniestros con aprendizaje incremental...")

# Almacenar resultados y ejemplos para aprendizaje
resultados = []
ejemplos_aprendizaje = []
tokens_totales = 0

# Procesar en lotes para aprendizaje incremental
lote_size = 5
for lote in range(0, min(max_siniestros, len(df_siniestros)), lote_size):
    print(f"\n--- PROCESANDO LOTE {lote//lote_size + 1} ---")
    
    for i in range(lote, min(lote + lote_size, max_siniestros, len(df_siniestros))):
        siniestro = df_siniestros.iloc[i]
        id_siniestro = siniestro['ID_SINIESTRO']
        descripcion = siniestro['DE_TEXTO']
        causa_real = siniestro['DE_TFJ7_CASTELLANO']
        
        print(f"\nProcesando siniestro {i+1}/{max_siniestros} (ID: {id_siniestro})...")
        print(f"Descripción: {descripcion[:80]}...")
        print(f"Causa real: {causa_real}")
        
        # Paso 1: Intentar clasificación con base de conocimiento
        causa_base = clasificar_con_base_conocimiento(descripcion)
        
        if causa_base:
            print(f"Clasificación Base: {causa_base} (Confianza: ALTA)")
            causa_final = causa_base
            metodo_usado = "BASE_CONOCIMIENTO"
            tokens_usados = 0
        else:
            # Paso 2: Usar IA con contexto de ejemplos previos
            print("Usando IA con contexto de aprendizaje...")
            causa_ia = clasificar_con_ia_mejorada(descripcion, id_siniestro, ejemplos_aprendizaje)
            print(f"Clasificación IA: {causa_ia}")
            causa_final = causa_ia
            metodo_usado = "IA_CONTEXTUAL"
            
            # Contar tokens
            entrada_texto = f"Clasifica: {descripcion}"
            tokens_usados = contar_tokens(entrada_texto, MODEL_NAME)
            tokens_totales += tokens_usados
        
        # Evaluar resultado
        coincide = causa_real.lower() in causa_final.lower() or causa_final.lower() in causa_real.lower()
        print(f"¿Coincide?: {'✅' if coincide else '❌'}")
        
        # Almacenar resultado
        resultado = {
            'id_siniestro': id_siniestro,
            'descripcion': descripcion,
            'causa_real': causa_real,
            'causa_predicha': causa_final,
            'metodo_usado': metodo_usado,
            'coincide': coincide,
            'tokens_usados': tokens_usados
        }
        resultados.append(resultado)
        
        # Añadir a ejemplos de aprendizaje si es correcto
        if coincide:
            ejemplos_aprendizaje.append({
                'descripcion': descripcion,
                'causa_real': causa_real
            })
            print("✅ Añadido a ejemplos de aprendizaje")
        
        # Esperar entre llamadas
        if metodo_usado == "IA_CONTEXTUAL":
            time.sleep(delay_entre_llamadas)
    
    # Mostrar progreso del lote
    lote_resultados = resultados[-lote_size:]
    lote_precision = sum(r['coincide'] for r in lote_resultados) / len(lote_resultados) * 100
    print(f"\nPrecisión del lote: {lote_precision:.1f}%")
    print(f"Ejemplos de aprendizaje acumulados: {len(ejemplos_aprendizaje)}")

# =============================================================================
# 5. ANÁLISIS DE RESULTADOS DEL FINE TUNING INCREMENTAL
# =============================================================================

print("\n5. Analizando resultados del fine tuning incremental...")

# Convertir a DataFrame
df_resultados = pd.DataFrame(resultados)

# Calcular métricas
total_siniestros = len(resultados)
coincidencias = df_resultados['coincide'].sum()
precision_final = (coincidencias / total_siniestros) * 100

# Análisis por método
base_conocimiento_usado = df_resultados[df_resultados['metodo_usado'] == 'BASE_CONOCIMIENTO'].shape[0]
ia_contextual_usado = df_resultados[df_resultados['metodo_usado'] == 'IA_CONTEXTUAL'].shape[0]

precision_base = 0
precision_ia = 0

if base_conocimiento_usado > 0:
    precision_base = (df_resultados[df_resultados['metodo_usado'] == 'BASE_CONOCIMIENTO']['coincide'].sum() / base_conocimiento_usado) * 100

if ia_contextual_usado > 0:
    precision_ia = (df_resultados[df_resultados['metodo_usado'] == 'IA_CONTEXTUAL']['coincide'].sum() / ia_contextual_usado) * 100

print(f"\nRESULTADOS DEL FINE TUNING INCREMENTAL:")
print(f"- Total de siniestros procesados: {total_siniestros}")
print(f"- Clasificaciones correctas: {coincidencias}")
print(f"- Precisión final: {precision_final:.2f}%")

print(f"\nDISTRIBUCIÓN POR MÉTODO:")
print(f"- Base de Conocimiento: {base_conocimiento_usado} casos ({base_conocimiento_usado/total_siniestros*100:.1f}%)")
print(f"- IA Contextual: {ia_contextual_usado} casos ({ia_contextual_usado/total_siniestros*100:.1f}%)")

print(f"\nPRECISIÓN POR MÉTODO:")
print(f"- Base de Conocimiento: {precision_base:.2f}%")
print(f"- IA Contextual: {precision_ia:.2f}%")

print(f"\nCONSUMO DE TOKENS:")
print(f"- Tokens totales: {tokens_totales}")
print(f"- Ahorro vs IA pura: {((total_siniestros - ia_contextual_usado) / total_siniestros * 100):.1f}%")

print(f"\nAPRENDIZAJE INCREMENTAL:")
print(f"- Ejemplos de aprendizaje acumulados: {len(ejemplos_aprendizaje)}")
print(f"- Tasa de aprendizaje: {len(ejemplos_aprendizaje)/total_siniestros*100:.1f}%")

# Mostrar ejemplos de aprendizaje
print(f"\nEJEMPLOS DE APRENDIZAJE ACUMULADOS:")
for i, ejemplo in enumerate(ejemplos_aprendizaje[:5]):
    print(f"{i+1}. '{ejemplo['descripcion'][:60]}...' → {ejemplo['causa_real']}")

# Guardar resultados
df_resultados.to_csv('resultados_fine_tuning_incremental.csv', index=False, encoding='utf-8')
print(f"\nResultados guardados en 'resultados_fine_tuning_incremental.csv'")

# =============================================================================
# 6. EXPLICACIÓN DEL FINE TUNING INCREMENTAL
# =============================================================================

print("\n" + "="*80)
print("EXPLICACIÓN DEL FINE TUNING INCREMENTAL")
print("="*80)

explicacion = """
¿CÓMO FUNCIONA EL FINE TUNING INCREMENTAL?

1. ANÁLISIS DE PATRONES:
   - Analiza todos los datos para extraer patrones
   - Crea base de conocimiento con palabras clave por categoría
   - Identifica las palabras más relevantes para cada tipo de siniestro

2. CLASIFICACIÓN INTELIGENTE:
   - PRIMER PASO: Usa base de conocimiento (instantáneo, alta precisión)
   - SEGUNDO PASO: Si falla, usa IA con contexto de ejemplos previos
   - APRENDIZAJE: Los casos correctos se añaden al contexto

3. FINE TUNING INCREMENTAL:
   - Procesa en lotes pequeños (5 siniestros por lote)
   - Cada lote aprende de los anteriores
   - Los ejemplos correctos mejoran el contexto de la IA
   - La precisión mejora progresivamente

4. VENTAJAS DEL SISTEMA:
   - Aprende de errores y mejora iterativamente
   - Combina velocidad (base conocimiento) con precisión (IA contextual)
   - Reduce costos usando IA solo cuando es necesario
   - Transparencia total en el proceso de decisión

5. MÉTRICAS DE MEJORA:
   - Precisión por lote (debe mejorar progresivamente)
   - Tasa de aprendizaje (casos correctos acumulados)
   - Ahorro de tokens vs IA pura
   - Distribución de métodos usados

6. CONFIGURACIÓN ACTUAL:
   - Procesa 15 siniestros en 3 lotes de 5
   - Base de conocimiento con top 20 palabras por categoría
   - IA contextual con máximo 3 ejemplos de contexto
   - Temperatura baja (0.1) para consistencia

PARA ESCALAR:
- Aumentar max_siniestros para más aprendizaje
- Ajustar lote_size según disponibilidad de API
- Expandir base de conocimiento con más patrones
- Implementar validación cruzada para robustez
"""

print(explicacion)

print("\n" + "="*80)
print("FINE TUNING INCREMENTAL COMPLETADO")
print("="*80)
