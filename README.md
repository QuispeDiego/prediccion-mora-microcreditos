# Predicción de mora temprana en microcréditos MYPE
 
Proyecto Integrador de Data Science – **Data Mining Tools (CC209)**, Universidad Peruana de Ciencias Aplicadas.
Entrega actual: **Trabajo Parcial (TP1)**.
 
**Integrantes:**
- Paul Reynier
- Juan Manuel Diaz Lopez
- Marco Antonio Luciano Cabrera Díaz
- Diego Eloy Quispe Palacin
---
 
## Problema
 
Las microfinancieras peruanas financian a micro y pequeñas empresas que, en muchos casos, operan de manera informal y sin registros financieros ordenados. La evaluación crediticia depende en gran medida de la información declarada por el cliente, lo que dificulta anticipar qué créditos no serán pagados.
 
**Pregunta principal:** ¿puede un modelo estimar, al momento de la evaluación, la probabilidad de que un crédito MYPE supere los 30 días de atraso en sus primeros 6 meses, mejor que una regla simple?
 
- **Tipo de problema:** clasificación binaria supervisada, con clases desbalanceadas.
- **Usuario:** el comité de créditos. El modelo entrega una probabilidad de mora como apoyo; la decisión final sigue siendo del comité.
## Datos
 
El dataset es **sintético**, generado por el grupo con autorización del docente mediante `src/generar_datos.py` (semilla fija `2026`, por lo que siempre produce el mismo archivo). Simula los créditos MYPE desembolsados por una entidad microfinanciera peruana.
 
| Característica | Valor |
|---|---|
| Archivo | `data/raw/creditos_mype.csv` |
| Unidad de análisis | Un crédito desembolsado (un cliente puede tener varios) |
| Período | Enero 2022 – diciembre 2024 (corte de extracción: 30/06/2025) |
| Variable objetivo | `mora_30d_6m`: 1 si el crédito superó 30 días de atraso en sus primeros 6 meses |
| Diccionario de variables | `data/diccionario_datos.md` |
 
Al ser datos simulados, las conclusiones describen el proceso generado y no pueden extrapolarse a la población real de microempresarios.
 
## Estructura del repositorio
 
```
prediccion-mora-microcreditos/
├── data/
│   ├── raw/                  # Datos crudos (creditos_mype.csv)
│   ├── processed/            # Datos limpios generados por el notebook 02
│   └── diccionario_datos.md  # Descripción de las variables
├── notebooks/
│   ├── 01_problema_y_eda.ipynb           # Problema, dataset y análisis exploratorio
│   ├── 02_calidad_y_preparacion.ipynb    # Calidad y preparación de datos
│   └── 03_modelado_y_evaluacion.ipynb    # Separación, pipeline, modelos y evaluación
├── src/
│   └── generar_datos.py      # Generador del dataset sintético
├── models/                   # Artefactos de modelos (TF1)
├── reports/
│   └── figures/              # Figuras usadas en el informe y la presentación
├── README.md
└── requirements.txt
```
 
## Cómo ejecutar
 
1. Clonar el repositorio e instalar las dependencias (Python 3.10 o superior):
```bash
   pip install -r requirements.txt
```
 
2. *(Opcional)* Regenerar el dataset. El archivo ya está incluido en `data/raw/`, así que este paso solo es necesario si se quiere verificar su procedencia:
```bash
   python src/generar_datos.py
```
 
3. Ejecutar los notebooks **en orden**, ya que cada uno usa la salida del anterior:
   1. `01_problema_y_eda.ipynb`
   2. `02_calidad_y_preparacion.ipynb` → genera `data/processed/creditos_limpio.csv`
   3. `03_modelado_y_evaluacion.ipynb` → usa el archivo generado por el notebook 02

## Técnica adicional — integrante 2 (TF1)

El notebook 05 ajusta imputación por mediana, escalado y K-Means únicamente en train (10 836 créditos); validation comprende 3 031 créditos de abril a septiembre de 2024. Se comparan K=2 a 8 con semilla 42: **K=2**, Silhouette **0,2746** e inercia **72 092,20**. PCA explica **50,89 %** en dos componentes. Los segmentos de menor y mayor escala presentan mora de **10,68 % y 2,98 %** en validation. La segmentación sirve para describir perfiles y auditar errores, no para aprobar automáticamente. Se guarda `models/segmentos.joblib` con variables, preprocesador y K-Means; su recarga reproduce las asignaciones.

## Análisis de errores — integrante 2 (TF1)

El notebook 06 usa exclusivamente validation y el modelo `final-TF1`, sin reentrenarlo, con umbral **0,26** leído de configuración: **156 VP, 2 587 VN, 177 FP y 111 FN**; recall **58,43 %**, precisión **46,85 %** y FNR **41,57 %**. Normal concentra **56/59** morosos no detectados. El cluster 1 tiene FNR **19/22 (86,36 %)**, con pocos casos; el cluster 0 concentra **92/111 FN**. Los FN tienen score mediano 581 y atraso mediano 0, frente a 454,5 y 63,5 en VP. Ejecutar 05 antes de 06; ambos conservan salidas y gráficos internos. Se utilizó scikit-learn **1.7.2**, compatible con el modelo guardado.

## Limitaciones — integrante 2 (TF1)

Datos sintéticos, créditos de clientes repetidos, sensibilidad de K-Means a extremos e imputación del score y grupos con pocos morosos limitan las conclusiones. Validation no es una evaluación independiente si se usó para seleccionar el modelo o umbral. No se utiliza test. Ingresos inflados y choques como El Niño son hipótesis sin medición suficiente para atribuir causas.

## Declaración de uso de IA — integrante 2 (TF1)

Se utilizó asistencia de IA para implementación, ejecución, verificación y redacción de los notebooks 05 y 06 y de estas secciones. Las cifras provienen de las ejecuciones conservadas; se diferenciaron resultados observados e hipótesis. El modelo supervisado final no fue modificado ni reentrenado.
