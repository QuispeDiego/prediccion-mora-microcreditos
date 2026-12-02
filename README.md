# Predicción de mora temprana en microcréditos MYPE

Proyecto Integrador de Data Science del curso **Data Mining Tools (CC209)**, Universidad Peruana de Ciencias Aplicadas. Esta versión corresponde al **Trabajo Final (TF1)**.

**Integrantes**
- Paul Reynier
- Juan Manuel Diaz Lopez
- Marco Antonio Luciano Cabrera Díaz
- Diego Eloy Quispe Palacin

---

## Problema

Las microfinancieras peruanas prestan a micro y pequeñas empresas que muchas veces operan de manera informal y sin registros financieros ordenados. Por eso, la evaluación depende en gran parte de lo que declara el cliente, y es difícil anticipar qué créditos no se pagarán.

La pregunta principal es si un modelo puede estimar, al momento de la evaluación, la probabilidad de que un crédito MYPE supere los 30 días de atraso en sus primeros 6 meses, y si lo hace mejor que una regla simple.

Se trata de un problema de clasificación binaria con clases desbalanceadas. El usuario es el comité de créditos, que recibe la probabilidad como apoyo, pero mantiene la decisión final.

## Datos

El dataset es **sintético** y fue generado por el grupo con autorización del docente, con una semilla fija. Simula los créditos MYPE desembolsados por una entidad microfinanciera peruana.

| Característica | Valor |
|---|---|
| Archivo | `data/raw/creditos_mype.csv` |
| Unidad de análisis | Un crédito desembolsado (un cliente puede tener varios) |
| Período | Enero 2022 a diciembre 2024 (corte de extracción 30/06/2025) |
| Variable objetivo | `mora_30d_6m`, que vale 1 si el crédito superó 30 días de atraso en sus primeros 6 meses |
| Diccionario de variables | `data/diccionario_datos.md` |

Como los datos son simulados, las conclusiones describen el proceso generado y no se pueden extender a la población real de microempresarios.

## Estructura del repositorio

```
prediccion-mora-microcreditos/
├── app/
│   └── app.py                # App Streamlit de demostración
├── data/
│   ├── raw/                  # Datos crudos
│   ├── processed/            # Datos limpios
│   └── diccionario_datos.md  # Descripción de las variables
├── models/                   # Modelo final, config.json y segmentos
├── notebooks/
│   ├── 01_problema_y_eda.ipynb           # Problema, dataset y análisis exploratorio
│   ├── 02_calidad_y_preparacion.ipynb    # Calidad y preparación de datos
│   ├── 03_modelado_y_evaluacion.ipynb    # Separación, pipeline, modelos y evaluación
│   ├── 04_experimentacion.ipynb          # CV temporal, MLflow, Optuna, umbral y test
│   ├── 05_tecnica_adicional.ipynb        # Segmentación con K-Means y PCA
│   ├── 06_errores.ipynb                  # Análisis de errores
│   └── 07_interpretabilidad.ipynb        # SHAP e importancia por permutación
├── reports/
│   ├── arquitectura.png      # Diagrama de arquitectura
│   └── figures/              # Figuras usadas en el informe y la presentación
├── src/
│   ├── datos.py              # Carga, separación temporal y preprocesador
│   └── limpieza.py           # Limpieza reutilizable
├── mlflow.db                 # Registro de experimentos
├── README.md
└── requirements.txt
```

## Cómo ejecutar

1. Clonar el repositorio, crear un entorno virtual e instalar las dependencias con Python 3.10 o superior.
```bash
python -m venv .venv
.venv\Scripts\activate          # En Windows; en Linux o Mac usar source .venv/bin/activate
pip install -r requirements.txt
```
   Conviene usar scikit-learn 1.7.2, que es la versión con la que se guardó el modelo.

2. El dataset ya está incluido en `data/raw/creditos_mype.csv`, así que no hace falta descargarlo.

3. De forma opcional, se puede verificar la limpieza desde la raíz del repositorio. El script repite los pasos del notebook 02 y comprueba que el resultado sea igual a `data/processed/creditos_limpio.csv`.
```bash
python -m src.limpieza
```

4. Ejecutar los notebooks en orden, ya que cada uno usa lo que genera el anterior.
   1. `01_problema_y_eda.ipynb`
   2. `02_calidad_y_preparacion.ipynb`, que genera los datos limpios
   3. `03_modelado_y_evaluacion.ipynb`, con los modelos del TP1
   4. `04_experimentacion.ipynb`, que guarda el modelo final y registra los experimentos en MLflow
   5. `05_tecnica_adicional.ipynb`, que guarda los segmentos
   6. `06_errores.ipynb`
   7. `07_interpretabilidad.ipynb`

5. Para ver los experimentos, ejecutar `mlflow ui --backend-store-uri sqlite:///mlflow.db` desde la raíz.

6. Para abrir la app, ejecutar `streamlit run app/app.py`.

Todo lo que depende del azar usa la semilla 42 y la separación de los datos es temporal y fija, de modo que los resultados se repiten en cada ejecución.

## Experimentación y modelo final

El notebook 04 compara modelos con una **validación cruzada temporal** de 4 folds dentro de train. Entre el entrenamiento y la validación se deja un espacio de 2 trimestres, porque la mora recién se conoce 6 meses después del desembolso. Además, cada experimento queda registrado en MLflow.

| Experimento (CV temporal) | ROC-AUC | Average precision |
|---|---|---|
| Regresión logística | 0.823 ± 0.013 | 0.514 ± 0.020 |
| Random Forest | 0.829 ± 0.015 | 0.509 ± 0.010 |
| HistGradientBoosting | 0.809 ± 0.024 | 0.476 ± 0.024 |
| Regresión logística + `class_weight` | 0.820 ± 0.012 | 0.514 ± 0.023 |
| Regresión logística + indicador de faltantes | 0.823 ± 0.013 | 0.515 ± 0.020 |
| HistGradientBoosting ajustado con Optuna (25 intentos) | — | 0.513 |

Se eligió la **regresión logística**, porque en validation empata con HistGradientBoosting ajustado, es estable entre folds y el comité puede interpretarla.

El umbral de **0.26** se fijó en validation buscando el menor costo, con un falso negativo 5 veces más caro que un falso positivo. Con este umbral se detectan 156 de 267 moras. Si el falso negativo costara 3 veces más, el umbral subiría a 0.36, y si costara 10 veces más, bajaría a 0.09.

Por último, el modelo se evaluó una sola vez en test (2024Q4).

| Métrica | Validation | Test |
|---|---|---|
| ROC-AUC | 0.861 | 0.845 |
| Average precision | 0.516 | 0.452 |
| Recall | 0.584 | 0.486 |
| Precisión | 0.468 | 0.388 |
| F1 | 0.520 | 0.431 |
| Costo por 100 créditos | 24.2 | 31.0 |

En test el modelo ordena el riesgo casi igual de bien, aunque detecta menos moras con el mismo umbral (69 de 142). Como test es otro período y tiene pocas moras, conviene seguir de cerca el recall con datos nuevos.

**Evolución respecto al TP1**

| Elemento | TP1 | TF1 |
|---|---|---|
| Separación | Un corte temporal | Los mismos cortes, más CV temporal con espacio de 6 meses |
| Preparación | Limpieza en el notebook 02 | Limpieza reutilizable en `src/limpieza.py` |
| Modelos | Regresión logística y Random Forest por defecto | Comparación sistemática, variantes y Optuna, eligiendo la regresión logística |
| Umbral | 0.30, elegido por tabla | 0.26, elegido por costo |
| Evaluación | Validation | Validation y una única evaluación en test |
| Herramientas | Notebooks | MLflow, modelo guardado y app Streamlit |

## Interpretabilidad

El notebook 07 explica el modelo final con **SHAP** y compara el resultado con la **importancia por permutación**.

Ambos métodos coinciden en que el historial crediticio es lo que más pesa. Las variables más importantes son la calificación SBS, los días máximos de atraso en los últimos 12 meses y el score de buró. En consecuencia, un score bajo, más días de atraso o una peor calificación aumentan la probabilidad de mora.

Además, la explicación de un crédito individual muestra cuánto suma cada variable a su predicción. Así, el comité puede justificar por qué una solicitud pasa a revisión.

Sin embargo, estas explicaciones muestran cómo usa el modelo las variables, pero no las causas de la mora. También hay que considerar que las variables relacionadas entre sí se reparten la importancia y que los datos son sintéticos.

## Aplicación de demostración

La app en Streamlit (`app/app.py`) carga el modelo final y su umbral desde la carpeta `models/`. No vuelve a entrenar nada, solo predice.

Para usarla, se ejecuta `streamlit run app/app.py` desde la raíz del repositorio. Luego se completan los datos de la solicitud y se pulsa **Estimar riesgo**. Si el cliente no tiene historial crediticio, basta con marcar la casilla correspondiente.

La app muestra la probabilidad de mora y, si supera el umbral, recomienda derivar la solicitud al comité. Por ejemplo, un perfil típico obtiene 4.1 %, mientras que un cliente con 120 días de atraso obtiene 27.0 %. En todos los casos, la decisión final es del comité.

**Arquitectura**

![Arquitectura](reports/arquitectura.png)

Primero, los datos crudos se limpian y se separan por fecha. Después, el notebook 04 entrena y guarda el modelo final. Por último, los notebooks 05, 06 y 07 y la app usan ese mismo modelo, con el mismo umbral y las mismas columnas.

**Matriz de decisiones de herramientas**

| Necesidad | Herramienta elegida | Alternativa considerada | Motivo |
|---|---|---|---|
| Preprocesamiento y modelos | scikit-learn (`Pipeline`) | Código manual con pandas | Aplica la misma transformación en todos los datos y en la app, sin fuga de información |
| Registro de experimentos | MLflow | Tablas en el notebook | Guarda los parámetros y métricas de cada prueba para compararlas |
| Ajuste de hiperparámetros | Optuna | `GridSearchCV` | Busca de forma más eficiente con el mismo número de intentos |
| Interpretabilidad | SHAP y permutación | Solo coeficientes | Explica cada predicción y se contrasta con otro método |
| Segmentación | K-Means con PCA | Reglas manuales | Encuentra perfiles sin usar la mora y permite verlos en 2D |
| Guardar el modelo | joblib con `config.json` | pickle sin configuración | El umbral y las columnas se guardan junto al modelo |
| Demostración | Streamlit | Flask o Power BI | Permite crear la app en un solo archivo de Python |
| Control de versiones | Git y GitHub | Archivos compartidos | Cada integrante trabaja en su archivo y los cambios se integran sin conflictos |

## Técnica adicional

El notebook 05 agrupa los créditos con K-Means, ajustado solo con train. Después de comparar entre 2 y 8 grupos, se eligieron **2 segmentos**, que en validation tienen tasas de mora muy distintas (10.7 % y 3.0 %). Además, con PCA se pueden ver en dos dimensiones, que explican el 50.9 % de la variación.

Esta segmentación sirve para describir perfiles y revisar dónde falla el modelo, pero no para aprobar créditos de forma automática.

## Análisis de errores

El notebook 06 revisa los aciertos y errores del modelo final en validation, con el umbral de 0.26. El modelo detecta 156 moras y deja pasar 111, mientras que marca como riesgosos a 177 buenos pagadores.

Entre los morosos con calificación "Normal", el modelo no detectó a 56 de 59. Es decir, le cuesta reconocer la mora en clientes que parecían tener un buen historial.

## Limitaciones

Los datos son sintéticos, un mismo cliente puede tener varios créditos y algunos grupos tienen pocas moras, lo que limita las conclusiones. Además, K-Means es sensible a los valores extremos. Por último, validation se usó para elegir el modelo y el umbral, por lo que solo test es una evaluación independiente.

## Conclusiones

Con la información disponible al evaluar la solicitud, el modelo ordena bien el riesgo de mora y detecta cerca de la mitad de las moras en test. Además, los modelos más complejos no mejoraron los resultados, y el historial crediticio resultó ser lo más importante.

Sin embargo, no se puede concluir que estas variables causen la mora ni que el desempeño se mantenga en el tiempo. Tampoco se pueden aplicar los resultados a clientes reales, ya que los datos son sintéticos.

Usar el modelo en otra entidad o en otra época sin reentrenarlo sería riesgoso, al igual que usarlo como una decisión automática. Por eso, como trabajo futuro se propone validarlo con datos reales, estimar el costo real de cada error y revisar el modelo cada trimestre.

## Declaración de uso de IA

Se utilizó asistencia de IA para verificar y redactar los notebooks y este README. Las cifras provienen de las ejecuciones guardadas en los notebooks, y el modelo final no fue modificado después de su evaluación.
