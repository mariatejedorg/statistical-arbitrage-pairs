"""Parámetros del arbitraje estadístico: universo de pares, ventanas walk-forward, reglas de
entrada y salida, costes y control del sobreajuste.
"""

# Universo: acciones del mismo sector (petróleo y gas de EE. UU.: integradas, exploración,
# refino y servicios). Los pares tienen sentido entre empresas expuestas al mismo factor común
# (el crudo). Solo empresas que siguen cotizando hoy: Hess y Marathon Oil, compradas en 2024-25,
# no tienen precios recientes. Eso introduce un sesgo de supervivencia, declarado en el README.
UNIVERSE = ["XOM", "CVX", "COP", "EOG", "OXY", "DVN", "APA", "PSX", "VLO", "MPC", "SLB", "HAL"]

# Historia descargada.
HISTORY_PERIOD = "10y"

# Sesiones de la ventana de formación (donde se eligen pares y se fijan sus parámetros).
FORMATION_DAYS = 252

# Sesiones de la ventana de trading que sigue a cada formación (fuera de muestra).
TRADING_DAYS = 126

# Pares operados a la vez en cada ventana (los de vida media más corta entre los cointegrados).
N_PAIRS = 5

# Vida media máxima admitida, en sesiones: un par que tarda meses en revertir no se opera.
MAX_HALF_LIFE = 30.0

# Nivel del test de Engle-Granger.
SIGNIFICANCE_LEVEL = 0.05

# Retardos del test ADF sobre los residuos.
ADF_LAGS = 1

# Z-score a partir del cual se abre una posición, y por debajo del cual se cierra.
ENTRY_Z = 2.0
EXIT_Z = 0.5

# Coste por operación, en puntos básicos del nominal negociado (ida o vuelta).
TRANSACTION_COST_BP = 10.0

# Sesiones de bolsa por año, para anualizar.
TRADING_DAYS_PER_YEAR = 252

# Bootstrap estacionario: longitud media de bloque (sesiones), muestras y semilla.
BOOTSTRAP_BLOCK = 20
BOOTSTRAP_SAMPLES = 2000
SEED = 7
