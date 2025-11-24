# MovieLens 25M Recommender System

Este proyecto es un sistema de recomendación completo utilizando el dataset MovieLens 25M. Incluye análisis exploratorio de datos (EDA), preprocesamiento, modelos de filtrado colaborativo (Matrix Factorization) y una API REST para servir recomendaciones.

## Estructura del Proyecto

```
│── data/
│   ├── raw/          # Coloca aquí los archivos CSV de MovieLens 25M (ratings.csv, movies.csv, etc.)
│   └── processed/    # Datos procesados y matrices dispersas
│── notebooks/        # Jupyter Notebooks para análisis y experimentación
│── src/              # Código fuente modular
│── models/           # Modelos entrenados serializados
│── api/              # API FastAPI
│── requirements.txt  # Dependencias del proyecto
│── README.md         # Este archivo
```

## Configuración del Entorno

1.  **Clonar el repositorio o descargar el código.**
2.  **Crear un entorno virtual (opcional pero recomendado):**
    ```bash
    python -m venv venv
    # En Windows:
    .\venv\Scripts\activate
    # En Linux/Mac:
    source venv/bin/activate
    ```
3.  **Instalar dependencias:**
    ```bash
    pip install -r requirements.txt
    ```

## Datos

Descarga el dataset MovieLens 25M desde [grouplens.org](https://grouplens.org/datasets/movielens/25m/) y extrae los archivos en `data/raw/`. Deberías tener `data/raw/ratings.csv` y `data/raw/movies.csv` como mínimo.

## Pipeline de Ejecución

El flujo de trabajo recomendado es seguir los notebooks en orden:

1.  **01_EDA.ipynb**: Exploración inicial de los datos.
2.  **02_Preprocessing.ipynb**: Limpieza y generación de matrices de interacción.
3.  **03_Model_Baseline.ipynb**: Modelos base para comparación.
4.  **04_Model_MatrixFactorization.ipynb**: Entrenamiento del modelo principal (ALS/Neural MF).
5.  **05_Evaluation.ipynb**: Evaluación comparativa.

## API

Para iniciar la API de recomendaciones:

```bash
uvicorn api.main:app --reload
```

La API estará disponible en `http://localhost:8000`.

### Endpoints

*   `GET /recommend/{user_id}`: Obtiene recomendaciones para un usuario específico.

Ejemplo: `http://localhost:8000/recommend/1`

## Tecnologías

*   Python 3.8+
*   Pandas, NumPy
*   Implicit (ALS) / PyTorch
*   FastAPI
