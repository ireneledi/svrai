# Guía del código: Q-learning en el dilema del prisionero iterado

## 1. Objetivo

El script `qlearning_ipd.py` simula el dilema del prisionero iterado y estudia si un agente que aprende por Q-learning llega a cooperar. Para ello se varían tres factores: la memoria del agente, el factor de descuento (gamma) y el tipo de oponente. Los resultados se guardan en archivos CSV y figuras.

## 2. El juego

Las acciones se codifican como enteros: `C = 0` (cooperar) y `D = 1` (traicionar). Los pagos siguen los valores habituales de Axelrod (T=5, R=3, P=1, S=0) y se almacenan en la matriz `PAGO[mi_accion][accion_del_otro]`. Dos `assert` comprueban que los valores definen un dilema del prisionero válido.

Con esta codificación, la tasa de cooperación de una partida se calcula como `1 - media(acciones)`.

## 3. El estado

El agente solo puede aprender aquello que su estado le permite distinguir. Por ello se definen tres niveles de memoria, que se eligen con el parámetro `modo`:

| Modo | Estados | Qué recuerda el agente |
|------|---------|------------------------|
| `none` | 1 | nada |
| `opp` | 3 | la última acción del oponente (más un estado de inicio) |
| `joint` | 5 | su última acción y la del oponente (más un estado de inicio) |

La función `codificar_estado` convierte las últimas acciones en un índice. En la primera ronda ambas valen `None`, lo que activa el estado de inicio.

## 4. Los jugadores

### AgenteQ

Implementa Q-learning tabular. La tabla `Q` tiene una fila por estado y una columna por acción, y empieza en cero. Sus métodos principales son:

- `actuar`: calcula el estado actual y elige una acción con política epsilon-greedy (con probabilidad epsilon explora al azar; en otro caso elige la acción con mayor valor Q). Los empates se resuelven al azar.
- `aprender`: tras cada ronda actualiza la tabla con la regla estándar de Q-learning, usando la recompensa recibida y el estado siguiente.
- `politica_greedy`: devuelve la acción preferida en cada estado, útil para analizar qué ha aprendido el agente.

### EstrategiaFija

Representa a un oponente que no aprende y cuya regla solo depende de la última acción del rival. Comparte interfaz con `AgenteQ`, de modo que ambos se pueden usar indistintamente en el bucle de juego. Se definen tres:

- `TFT` (Tit-for-Tat): empieza cooperando y después copia la última acción del otro.
- `AllD`: traiciona siempre.
- `AllC`: coopera siempre.

## 5. Bucle de juego y entrenamiento

### Configuración

La clase `Config` agrupa los parámetros principales:

| Parámetro | Valor por defecto | Descripción |
|-----------|-------------------|-------------|
| `alpha` | 0.1 | tasa de aprendizaje |
| `eps_ini`, `eps_min` | 1.0 y 0.01 | epsilon inicial y mínimo |
| `frac_decay` | 0.8 | fracción del entrenamiento en que epsilon decrece |
| `pasos_train` | 50 000 | rondas de entrenamiento |
| `rondas_eval` | 1 000 | rondas de evaluación |
| `n_semillas` | 20 | repeticiones con semillas distintas |
| `gamma_ref` | 0.95 | gamma usado en los experimentos 2 a 6 |

La función `epsilon_en` hace que epsilon baje linealmente desde su valor inicial hasta el mínimo, de forma que el agente explora mucho al principio y casi nada al final.

### Funciones principales

- `jugar(a, b, rondas, eps_en, aprende)`: ejecuta una partida continua. En cada ronda ambos jugadores eligen acción a partir de lo ocurrido en la ronda anterior y, si `aprende` es verdadero, actualizan su tabla. Devuelve las acciones jugadas por ambos.
- `experimento(modo, gamma, oponente, cfg, semilla)`: entrena un agente contra el oponente indicado y después lo evalúa con epsilon igual a cero y sin aprendizaje. Devuelve las tasas de cooperación medidas en la evaluación.
- `repetir`: ejecuta `experimento` para todas las semillas y devuelve la lista de resultados. Cada semilla fija los generadores aleatorios, lo que hace los resultados reproducibles.

El entrenamiento se plantea como una única partida larga, sin episodios.

## 6. Referencia exacta y análisis de políticas

La función `optimo_vs_tft` calcula de forma exacta el comportamiento óptimo frente a un TFT fijo mediante value iteration. Su resultado sirve como referencia para comprobar si el agente aprende lo que debería.

La función `clasificar` toma la política aprendida con memoria `joint` y la compara con estrategias conocidas (TFT, Grim, Pavlov, AllD y AllC). Si no coincide con ninguna, la etiqueta como `otra`.

## 7. Experimentos

| Función | Qué estudia |
|---------|-------------|
| `exp1_barrido_gamma_memoria` | cooperación de dos agentes Q según gamma y tipo de memoria; genera un mapa de calor |
| `exp2_oponentes` | cooperación del agente frente a Q, TFT, AllD y AllC |
| `exp3_umbral_vs_tft` | cooperación frente a TFT para distintos valores de gamma, comparada con el óptimo exacto |
| `exp4_politicas` | qué política concreta aprende el agente y cuántas semillas terminan cooperando, traicionando o en un resultado mixto |
| `exp5_curva_aprendizaje` | evolución de la cooperación a lo largo del entrenamiento |
| `exp6_barrido_epsilon` | sensibilidad del resultado al calendario de exploración |

Todos imprimen una tabla por pantalla y guardan sus datos en CSV. Los experimentos 1, 3, 5 y 6 generan además una figura. El experimento 4 solo muestra su resultado por pantalla.

## 8. Ejecución

El script necesita Python 3 y `matplotlib`. El comando básico es:

```
python qlearning_ipd.py --quick
```

La opción `--quick` ejecuta una versión rápida con menos semillas y menos pasos. Otras opciones:

- `--seeds N`: número de semillas por configuración.
- `--steps N`: rondas de entrenamiento.
- `--out CARPETA`: carpeta de salida (por defecto, `resultados`).
- `--solo-exp6`: ejecuta únicamente el experimento 6.
