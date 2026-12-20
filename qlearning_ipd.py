"""
¿Aprenden dos agentes Q-learning a cooperar en el dilema del prisionero iterado?

Trabajo teórico-práctico de SVRAI que abarca: T3 Planificación y Aprendizaje + T5 Multi-Agente

PREGUNTA
    En el dilema del prisionero iterado (IPD), ¿aprenden a cooperar dos agentes Q-learning? Estudiamos cómo depende de:
        (1) el ESTADO que ve el agente (propiedad de Markov, T3),
        (2) el factor de descuento gamma (T3), que hace de "probabilidad de que el juego continúe" (T5),
        (3) el OPONENTE (otro Q-learning, TFT fijo, Always Defect (AllD), Always Cooperate(AllC)).
    
    Buscamos dar respuesta a las siguientes cuatro preguntas:
        (1) ¿Qué información necesita el estado para que la cooperación sea siquiera alcanzable?  
        (2) ¿Cuándo compensa cooperar, y respeta Q-learning ese umbral teórico?  
        (3) ¿La política aprendida es TFT o es otra?  
        (4) ¿Cambia el resultado según el oponente (otro Q-learning, TFT fijo, siempre-traiciona, siempre-coopera)?

DISEÑO
    1. Juego:       matriz de pagos T > R > P > S y  2R > T + S.
    2. Agente:      Q-learning tabular, epsilon-greedy con epsilon decreciente.
    3. Oponentes:   estrategias fijas (TFT, AllD, AllC).
    4. Bucle:       una partida larga y continua (sin "episodios"), porque en un MDP con descuento el horizonte es infinito.
    5. Evaluación:  tras entrenar, se juega con epsilon = 0 y sin aprender, y se mide la tasa de cooperación de la política aprendida.
    6. Referencia:  solución exacta (value iteration) del MDP "yo vs TFT", para contrastar lo que aprende el RL con el óptimo.
"""

import argparse
import csv
import random
import statistics as st
from statistics import median
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
import matplotlib.pyplot as plt

# =============================
# 1. EL JUEGO: dilema del prisionero
# =============================
C, D = 0, 1                      # acciones: 0 = Cooperar, 1 = Traicionar (Defect)
NOMBRE_ACCION = "CD"

# Pagos de Axelrod.  
# T = tentación, R = recompensa por cooperar, P = castigo mutuo, S = pago del "ingenuo" (sucker).
T, R, P, S = 5, 3, 1, 0
assert T > R > P > S, "Para ser un dilema del prisionero: T > R > P > S"
assert 2 * R > T + S, "Para que cooperar siempre sea mejor que turnarse: 2R > T+S"

# PAGO[mi_accion][accion_del_otro] = mi recompensa en esa ronda
PAGO = [[R, S],
        [T, P]]

# Umbrales teóricos de gamma frente a un TFT fijo:
#   - cooperar siempre >= traicionar siempre      : (T-R)/(T-P) = 1/2  (castigo permanente)
#   - cooperar siempre >= desviarse una vez       : (T-R)/(R-S) = 2/3  (también frente a alternar)
#   - alternar D,C,D,C >= traicionar siempre      : (P-S)/(T-P) = 1/4
GAMMA_CASTIGO_PERMANENTE = (T - R) / (T - P)
GAMMA_DESVIACION_UNICA = (T - R) / (R - S)
GAMMA_ALTERNAR = (P - S) / (T - P)


# =============================
# 2. EL ESTADO
# =============================
# El agente solo puede aprender lo que su estado le deja distinguir.
# Comparamos tres diseños de estado (tres "memorias"):
#   "none"  : un único estado. Agente sin memoria.
#   "opp"   : última acción del oponente (+ estado inicial).
#   "joint" : par (mi última acción, última acción del oponente) (+ inicial).
MODOS_MEMORIA = ("none", "opp", "joint")
N_ESTADOS = {"none": 1, "opp": 3, "joint": 5}


def codificar_estado(modo, mi_ultima, su_ultima):
    """Convierte las últimas acciones (None en la primera ronda) en un índice.

    opp  : 0 = el otro jugó C, 1 = jugó D, 2 = inicio
    joint: 2*mi_ultima + su_ultima  ->  0=CC, 1=CD, 2=DC, 3=DD ; 4 = inicio
    """
    if modo == "none":
        return 0
    inicio = mi_ultima is None
    if modo == "opp":
        return 2 if inicio else su_ultima
    return 4 if inicio else 2 * mi_ultima + su_ultima


# =============================
# 3. JUGADORES
# =============================
class AgenteQ:
    """Q-learning tabular (T3):

        Q(s,a) <- Q(s,a) + alpha * [ r + gamma * max_a' Q(s',a') - Q(s,a) ]

    Política: epsilon-greedy.  Q se inicializa a 0 y los empates se rompen al azar (así no hay sesgo oculto hacia cooperar o traicionar).
    """

    def __init__(self, modo, gamma, alpha, rng):
        self.modo, self.gamma, self.alpha, self.rng = modo, gamma, alpha, rng
        self.Q = [[0.0, 0.0] for _ in range(N_ESTADOS[modo])]
        self._s = None      # estado y acción de la ronda en curso (para aprender)
        self._a = None

    def _mejor_accion(self, s):
        q = self.Q[s]
        if q[C] == q[D]:
            return self.rng.choice((C, D))
        return C if q[C] > q[D] else D

    def actuar(self, mi_ultima, su_ultima, eps):
        # OJO: el estado "inicio" solo se visita en la primera ronda de cada partida, es decir,
        # una vez en todo el entrenamiento. Su Q es casi ruido y decide la jugada de apertura
        # de la evaluación (afecta como mucho a la primera ronda, o a la secuencia entera si la
        # política aprendida depende de cómo se abre, p. ej. Grim contra Grim).
        s = codificar_estado(self.modo, mi_ultima, su_ultima)
        if self.rng.random() < eps:             # explorar
            a = self.rng.choice((C, D))
        else:                                   # explotar
            a = self._mejor_accion(s)
        self._s, self._a = s, a
        return a

    def aprender(self, recompensa, mi_ultima, su_ultima):
        """Se llama tras la ronda; (mi_ultima, su_ultima) ya incluyen lo jugado."""
        s2 = codificar_estado(self.modo, mi_ultima, su_ultima)
        objetivo = recompensa + self.gamma * max(self.Q[s2])
        self.Q[self._s][self._a] += self.alpha * (objetivo - self.Q[self._s][self._a])

    def politica_greedy(self):
        """Acción preferida por estado ('?' si Q aún está empatado)."""
        return ["?" if q[C] == q[D] else NOMBRE_ACCION[C if q[C] > q[D] else D]
                for q in self.Q]


class EstrategiaFija:
    """Oponente con regla fija: no aprende. La regla ve la última acción del otro."""

    def __init__(self, nombre, regla):
        self.nombre, self.regla = nombre, regla

    def actuar(self, mi_ultima, su_ultima, eps):
        return self.regla(su_ultima)

    def aprender(self, *args):
        pass


OPONENTES_FIJOS = {
    # Tit-for-Tat: empieza cooperando y luego copia lo último que hizo el otro
    "TFT":  EstrategiaFija("TFT", lambda su: C if su is None else su),
    "AllD": EstrategiaFija("AllD", lambda su: D),    # siempre traiciona
    "AllC": EstrategiaFija("AllC", lambda su: C),    # siempre coopera
}


# =============================
# 4. BUCLE DE JUEGO Y PROTOCOLO DE ENTRENAMIENTO / EVALUACIÓN
# =============================
@dataclass
class Config:
    alpha: float = 0.1           # tasa de aprendizaje (constante, entorno no estacionario)
    eps_ini: float = 1.0         # exploración inicial: al principio, todo aleatorio
    eps_min: float = 0.01        # exploración residual al final
    frac_decay: float = 0.8      # fracción del entrenamiento en que epsilon decrece
    pasos_train: int = 50_000    # rondas de entrenamiento (partida continua)
    rondas_eval: int = 1_000     # rondas de evaluación greedy
    n_semillas: int = 20         # repeticiones independientes por configuración
    gamma_ref: float = 0.95      # gamma "de referencia" para los experimentos 2 y 3


def epsilon_en(t, cfg):
    """Decrecimiento lineal hasta eps_min: explorar mucho al principio, explotar al final."""
    tramo = cfg.frac_decay * cfg.pasos_train
    return max(cfg.eps_min, cfg.eps_ini * (1.0 - t / tramo))


def jugar(a, b, rondas, eps_en, aprende):
    """Juega `rondas` rondas entre a y b. Devuelve las listas de acciones de ambos."""
    ult_a = ult_b = None
    acc_a, acc_b = [], []
    for t in range(rondas):
        eps = eps_en(t)
        x = a.actuar(ult_a, ult_b, eps)            # decisiones simultáneas
        y = b.actuar(ult_b, ult_a, eps)
        if aprende:
            a.aprender(PAGO[x][y], x, y)
            b.aprender(PAGO[y][x], y, x)
        ult_a, ult_b = x, y
        acc_a.append(x)
        acc_b.append(y)
    return acc_a, acc_b


def tasa_coop(acciones):
    return 1.0 - sum(acciones) / len(acciones)     # D=1, así que coop = 1 - media


def crear_oponente(nombre, modo, gamma, cfg, semilla):
    """'Q' crea un segundo agente Q-learning (misma memoria y gamma); el resto, fijos."""
    if nombre == "Q":
        return AgenteQ(modo, gamma, cfg.alpha, random.Random(semilla * 7919 + 2))
    return OPONENTES_FIJOS[nombre]


def experimento(modo, gamma, oponente, cfg, semilla):
    """Un entrenamiento + una evaluación. Devuelve (agente, oponente, coop_agente, coop_oponente)."""
    agente = AgenteQ(modo, gamma, cfg.alpha, random.Random(semilla * 7919 + 1))
    rival = crear_oponente(oponente, modo, gamma, cfg, semilla)

    jugar(agente, rival, cfg.pasos_train, lambda t: epsilon_en(t, cfg), aprende=True)
    xa, xb = jugar(agente, rival, cfg.rondas_eval, lambda t: 0.0, aprende=False)
    return agente, rival, tasa_coop(xa), tasa_coop(xb)


def repetir(modo, gamma, oponente, cfg):
    """Repite con n_semillas; devuelve la lista de tasas de cooperación del agente principal (en Q vs Q, la media de los dos agentes, por simetría)."""
    tasas = []
    for semilla in range(cfg.n_semillas):
        _, _, ca, cb = experimento(modo, gamma, oponente, cfg, semilla)
        tasas.append((ca + cb) / 2 if oponente == "Q" else ca)
    return tasas


# =============================
# 5. REFERENCIA EXACTA: value iteration frente a TFT (T3, ecuación de Bellman)
# =============================
def optimo_vs_tft(gamma, rondas=1000):
    """Resuelve exactamente el MDP 'yo contra un TFT fijo' y devuelve la tasa de cooperación de la política óptima.

    Frente a TFT el estado relevante es mi última acción s (TFT me copiará):
      - recompensa de jugar a en s:  PAGO[a][s]       (TFT juega s)
      - siguiente estado:            a
    Es un MDP de 2 estados y 2 acciones: se resuelve con la ecuación de Bellman.
    """
    V = [0.0, 0.0]
    for _ in range(5000):                                   # converge: gamma < 1
        V = [max(PAGO[a][s] + gamma * V[a] for a in (C, D)) for s in (C, D)]
    pi = [max((C, D), key=lambda a: PAGO[a][s] + gamma * V[a]) for s in (C, D)]

    s, coop = C, 0                                          # TFT abre cooperando
    for _ in range(rondas):
        a = pi[s]
        coop += (a == C)
        s = a
    return coop / rondas


# =============================
# 6. ANÁLISIS DE POLÍTICAS: ¿lo aprendido es Tit-for-Tat?
# =============================
# Con memoria "joint", el orden de estados es CC, CD, DC, DD (mi acción, su acción).
# Una política se resume con 4 letras = mi acción en cada uno de esos 4 estados.
POLITICAS_CONOCIDAS = {
    "CDCD": "TFT",       # copia lo último que hizo el otro
    "CDDD": "Grim",      # coopera solo si ambos cooperaron (castigo permanente)
    "CDDC": "Pavlov",    # win-stay, lose-shift: repite si le fue bien, cambia si no
    "DDDD": "AllD",
    "CCCC": "AllC",
}


def clasificar(agente):
    letras = "".join(agente.politica_greedy()[:4])
    return POLITICAS_CONOCIDAS.get(letras, "otra (" + letras + ")")


# =============================
# 7. SALIDA: tablas, CSV y figuras
# =============================
def resumen(tasas):
    m = st.mean(tasas)
    sd = st.pstdev(tasas)      # desviación típica poblacional (ddof=0) entre semillas
    return m, sd


def imprimir_tabla(titulo, cabecera, filas):
    print("\n" + "=" * 78 + "\n" + titulo + "\n" + "=" * 78)
    ancho = [max(len(str(c)) for c in col) for col in zip(cabecera, *filas)]
    print("  ".join(str(c).ljust(w) for c, w in zip(cabecera, ancho)))
    print("  ".join("-" * w for w in ancho))
    for f in filas:
        print("  ".join(str(c).ljust(w) for c, w in zip(f, ancho)))


def guardar_csv(ruta, cabecera, filas):
    with open(ruta, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cabecera)
        w.writerows(filas)


# =============================
# 8. EXPERIMENTOS
# =============================
GAMMAS_BARRIDO = [0.0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
GAMMAS_UMBRAL = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.65, 0.7, 0.75, 0.8, 0.9, 0.95]


def exp1_barrido_gamma_memoria(cfg, out, plt):
    """Q-learning vs Q-learning: tasa de cooperación según gamma y memoria."""
    resultados = {m: [] for m in MODOS_MEMORIA}
    filas_csv = []
    for modo in MODOS_MEMORIA:
        for g in GAMMAS_BARRIDO:
            m, sd = resumen(repetir(modo, g, "Q", cfg))
            resultados[modo].append(m)
            filas_csv.append((modo, g, round(m, 4), round(sd, 4)))
    cab = ["gamma"] + list(MODOS_MEMORIA)
    filas = [[g] + [f"{resultados[m][i]:.2f}" for m in MODOS_MEMORIA]
             for i, g in enumerate(GAMMAS_BARRIDO)]
    imprimir_tabla("EXP 1. Q-learning vs Q-learning: tasa de cooperación "
                   f"(media de {cfg.n_semillas} semillas)", cab, filas)
    guardar_csv(out / "exp1_gamma_memoria.csv", ["memoria", "gamma", "coop_media", "coop_std"], filas_csv)

    if plt:
        fig, ax = plt.subplots(figsize=(7, 2.8))
        datos = [resultados[m] for m in MODOS_MEMORIA]
        im = ax.imshow(datos, vmin=0, vmax=1, cmap="viridis", aspect="auto")
        ax.set_xticks(range(len(GAMMAS_BARRIDO)), [str(g) for g in GAMMAS_BARRIDO])
        ax.set_yticks(range(len(MODOS_MEMORIA)), MODOS_MEMORIA)
        ax.set_xlabel("gamma")
        ax.set_title("Tasa de cooperación (Q vs Q)")
        for i, fila in enumerate(datos):
            for j, v in enumerate(fila):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                        color="white" if v < 0.6 else "black", fontsize=8)
        fig.colorbar(im, ax=ax)
        fig.tight_layout()
        fig.savefig(out / "exp1_heatmap.png", dpi=150)
        plt.close(fig)


def exp2_oponentes(cfg, out):
    """¿Contra quién coopera el agente? (gamma de referencia fijo)."""
    g = cfg.gamma_ref
    filas, filas_csv = [], []
    for oponente in ("Q", "TFT", "AllD", "AllC"):
        fila = [oponente]
        for modo in MODOS_MEMORIA:
            m, sd = resumen(repetir(modo, g, oponente, cfg))
            fila.append(f"{m:.2f} ± {sd:.2f}")
            filas_csv.append((oponente, modo, g, round(m, 4), round(sd, 4)))
        filas.append(fila)
    imprimir_tabla(f"EXP 2. Tasa de cooperación del agente según oponente (gamma={g})",
                   ["oponente"] + list(MODOS_MEMORIA), filas)
    guardar_csv(out / "exp2_oponentes.csv",
                ["oponente", "memoria", "gamma", "coop_media", "coop_std"], filas_csv)


def exp3_umbral_vs_tft(cfg, out, plt):
    """Q-learning (memoria 'joint') contra TFT fijo vs. solución exacta del MDP.
    Aquí el entorno SÍ es estacionario, así que Q-learning debería converger."""
    filas, filas_csv, medias, optimos = [], [], [], []
    for g in GAMMAS_UMBRAL:
        m, sd = resumen(repetir("joint", g, "TFT", cfg))
        opt = optimo_vs_tft(g)
        medias.append(m)
        optimos.append(opt)
        filas.append([g, f"{m:.2f} ± {sd:.2f}", f"{opt:.2f}"])
        filas_csv.append((g, round(m, 4), round(sd, 4), round(opt, 4)))
    imprimir_tabla("EXP 3. Q-learning (joint) vs TFT fijo frente al óptimo exacto "
                   "(value iteration)", ["gamma", "coop Q-learning", "coop óptimo"], filas)
    print(f"Umbrales teóricos: castigo permanente = {GAMMA_CASTIGO_PERMANENTE:.3f}, "
          f"desviación única = {GAMMA_DESVIACION_UNICA:.3f}, "
          f"alternar vs traicionar = {GAMMA_ALTERNAR:.3f}")
    guardar_csv(out / "exp3_umbral_tft.csv",
                ["gamma", "coop_q_media", "coop_q_std", "coop_optimo"], filas_csv)

    if plt:
        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.plot(GAMMAS_UMBRAL, medias, "o-", label="Q-learning (media)")
        ax.plot(GAMMAS_UMBRAL, optimos, "s--", label="óptimo exacto")
        ax.axvline(GAMMA_ALTERNAR, color="green", ls=":", label="1/4")
        ax.axvline(GAMMA_CASTIGO_PERMANENTE, color="gray", ls=":", label="1/2")
        ax.axvline(GAMMA_DESVIACION_UNICA, color="red", ls=":", label="2/3")
        ax.set_xlabel("gamma")
        ax.set_ylabel("tasa de cooperación")
        ax.set_title("Q-learning vs TFT fijo")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / "exp3_umbral.png", dpi=150)
        plt.close(fig)


def exp4_politicas(cfg, out):
    """Qué política aprende realmente (memoria 'joint', gamma de referencia)."""
    g = cfg.gamma_ref
    for oponente in ("Q", "TFT"):
        cuenta = Counter()
        tasas = []
        ejemplo = None
        for semilla in range(cfg.n_semillas):
            agente, _, ca, cb = experimento("joint", g, oponente, cfg, semilla)
            cuenta[clasificar(agente)] += 1
            tasas.append(ca)
            if semilla == 0:
                ejemplo = agente
        etiqueta = "Q vs Q (agente 1)" if oponente == "Q" else "Q vs TFT"
        print("\n" + "=" * 78)
        print(f"EXP 4. Políticas aprendidas con memoria 'joint', gamma={g}  [{etiqueta}]")
        print("=" * 78)
        for nombre, n in cuenta.most_common():
            print(f"  {nombre:<18} {n:>3}/{cfg.n_semillas}")
        # reparto de resultados por semilla (muestra si hay dos 'regímenes')
        coop = sum(t > 0.9 for t in tasas)
        defe = sum(t < 0.1 for t in tasas)
        print(f"  Resultado por semilla: coopera (>0.9) = {coop}, traiciona (<0.1) = {defe}, "
              f"mixto = {len(tasas) - coop - defe}")
        print("  Tabla Q de la semilla 0 (filas = estado, columnas = acción):")
        nombres = ["CC", "CD", "DC", "DD", "inicio"]
        for i, q in enumerate(ejemplo.Q):
            print(f"    {nombres[i]:<7} Q(C)={q[C]:7.2f}  Q(D)={q[D]:7.2f}  -> {ejemplo.politica_greedy()[i]}")
        print("  (el estado se lee como [mi última acción][última del otro])")


def exp5_curva_aprendizaje(cfg, out, plt):
    """Evolución de la cooperación durante el entrenamiento (Q vs Q, joint).
    Muestra la no estacionariedad: cada agente es el entorno del otro."""
    g = cfg.gamma_ref
    ventana = max(1, cfg.pasos_train // 25)
    n_curvas = min(5, cfg.n_semillas)
    curvas = []
    for semilla in range(n_curvas):
        a = AgenteQ("joint", g, cfg.alpha, random.Random(semilla * 7919 + 1))
        b = AgenteQ("joint", g, cfg.alpha, random.Random(semilla * 7919 + 2))
        xa, xb = jugar(a, b, cfg.pasos_train, lambda t: epsilon_en(t, cfg), aprende=True)
        coop = [1 - (x + y) / 2 for x, y in zip(xa, xb)]
        curvas.append([sum(coop[i:i + ventana]) / ventana
                       for i in range(0, cfg.pasos_train - ventana + 1, ventana)])
    print("\n" + "=" * 78)
    print(f"EXP 5. Cooperación durante el entrenamiento (Q vs Q, joint, gamma={g}); "
          f"ventanas de {ventana} rondas")
    print("=" * 78)
    for s, c in enumerate(curvas):
        print(f"  semilla {s}: " + " ".join(f"{v:.2f}" for v in c))
    guardar_csv(out / "exp5_curvas.csv", ["semilla"] + [f"v{i}" for i in range(len(curvas[0]))],
                [[s] + [round(v, 4) for v in c] for s, c in enumerate(curvas)])

    if plt:
        fig, ax = plt.subplots(figsize=(6.5, 3.5))
        for s, c in enumerate(curvas):
            ax.plot(range(len(c)), c, label=f"semilla {s}")
        ax.set_xlabel(f"ventana de {ventana} rondas")
        ax.set_ylabel("tasa de cooperación (incluye exploración)")
        ax.set_title("Q vs Q durante el entrenamiento")
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out / "exp5_curvas.png", dpi=150)
        plt.close(fig)


# Calendarios de exploración del Exp. 6: (etiqueta, eps_min, frac_decay)
CONFIGS_EPS = [
    ("eps_min=0.01, decay=0.80 (base)", 0.01, 0.80),
    ("eps_min=0.05, decay=0.80",        0.05, 0.80),
    ("eps_min=0.10, decay=0.80",        0.10, 0.80),
    ("eps_min=0.01, decay=0.40",        0.01, 0.40),
    ("eps_min=0.01, decay=0.95",        0.01, 0.95),
]


def exp6_barrido_epsilon(cfg, out, plt):
    """H6: sensibilidad al calendario de exploración (Q vs Q, memoria 'joint', gamma de referencia).

    Para cada calendario mide (a) la tasa de cooperación en evaluación y cuántas semillas cooperan
    (> 0.9), traicionan (< 0.1) o quedan en un punto intermedio, y (b) en qué ronda del entrenamiento
    se instala el régimen cooperativo, comparada con la ronda en que epsilon llega a su mínimo.
    Usa las mismas semillas que experimento(), así que la configuración base reproduce el Exp. 1/2.
    'Inicio del régimen cooperativo' = primera ventana a partir de la cual la cooperación durante el
    entrenamiento (exploración incluida) ya no baja de 0.5.
    """
    g = cfg.gamma_ref
    ventana = max(1, cfg.pasos_train // 25)
    filas, filas_csv, filas_sem, todas_curvas = [], [], [], {}
    for etiqueta, eps_min, frac in CONFIGS_EPS:
        c = replace(cfg, eps_min=eps_min, frac_decay=frac)
        ronda_min = int(c.frac_decay * c.pasos_train)      # ronda en que epsilon llega a eps_min
        tasas, inicios, curvas = [], [], []
        for semilla in range(c.n_semillas):
            a = AgenteQ("joint", g, c.alpha, random.Random(semilla * 7919 + 1))
            b = AgenteQ("joint", g, c.alpha, random.Random(semilla * 7919 + 2))
            xa, xb = jugar(a, b, c.pasos_train, lambda t: epsilon_en(t, c), aprende=True)
            coop = [1 - (x + y) / 2 for x, y in zip(xa, xb)]
            curva = [sum(coop[i:i + ventana]) / ventana
                     for i in range(0, c.pasos_train - ventana + 1, ventana)]
            ya, yb = jugar(a, b, c.rondas_eval, lambda t: 0.0, aprende=False)
            tasa = (tasa_coop(ya) + tasa_coop(yb)) / 2
            inicio = None
            if tasa > 0.9 and curva[-1] >= 0.5:
                ultima_baja = max((i for i, v in enumerate(curva) if v < 0.5), default=-1)
                inicio = (ultima_baja + 1) * ventana
                inicios.append(inicio)
            tasas.append(tasa)
            curvas.append(curva)
            filas_sem.append((etiqueta, semilla, round(tasa, 4), "" if inicio is None else inicio))
        todas_curvas[etiqueta] = (curvas, ronda_min)
        m, sd = resumen(tasas)
        m_tft, sd_tft = resumen(repetir("joint", g, "TFT", c))   # contraste: oponente fijo, mismo calendario
        n_coop = sum(t > 0.9 for t in tasas)
        n_def = sum(t < 0.1 for t in tasas)
        n_mix = len(tasas) - n_coop - n_def
        tras = sum(i >= ronda_min - ventana for i in inicios)
        med = f"{int(median(inicios)):,}".replace(",", ".") if inicios else "-"
        filas.append([etiqueta, f"{m:.2f} ± {sd:.2f}", f"{n_coop}/{n_def}/{n_mix}",
                      f"{ronda_min:,}".replace(",", "."), med,
                      f"{tras}/{len(inicios)}" if inicios else "-",
                      f"{m_tft:.2f} ± {sd_tft:.2f}"])
        filas_csv.append((etiqueta, eps_min, frac, round(m, 4), round(sd, 4),
                          n_coop, n_def, n_mix, ronda_min,
                          "" if not inicios else int(median(inicios)),
                          tras, len(inicios), round(m_tft, 4), round(sd_tft, 4)))
    imprimir_tabla(f"EXP 6. Q vs Q, joint, gamma={g}: sensibilidad al calendario de epsilon "
                   f"({cfg.n_semillas} semillas)",
                   ["calendario", "coop media ± sd", "coop/traic/mixto", "eps llega a mín. en ronda",
                    "inicio cooperación (mediana)", "inicio >= mín. eps - 1 ventana", "coop vs TFT"], filas)
    print(f"(ventana = {ventana} rondas; 'inicio' solo cuenta semillas que cooperan en evaluación)")
    guardar_csv(out / "exp6_epsilon.csv",
                ["calendario", "eps_min", "frac_decay", "coop_media", "coop_std", "n_coop", "n_traic",
                 "n_mixto", "ronda_eps_min", "inicio_coop_mediana", "n_inicio_tras_min", "n_coop_inicio",
                 "coop_vs_tft_media", "coop_vs_tft_std"],
                filas_csv)
    guardar_csv(out / "exp6_epsilon_semillas.csv",
                ["calendario", "semilla", "coop_eval", "inicio_coop_ronda"], filas_sem)

    if plt:
        fig, axes = plt.subplots(2, 3, figsize=(11, 5.5), sharey=True)
        for ax, (etiqueta, (curvas, ronda_min)) in zip(axes.flat, todas_curvas.items()):
            for c_ in curvas:
                ax.plot(range(len(c_)), c_, lw=0.7, alpha=0.6)
            ax.axvline(ronda_min / ventana, color="red", ls=":", lw=1.2)
            ax.set_title(etiqueta, fontsize=8)
            ax.set_xlabel(f"ventana de {ventana} rondas", fontsize=7)
        for ax in axes.flat[len(todas_curvas):]:
            ax.axis("off")
        axes[0, 0].set_ylabel("cooperación (entrenamiento)")
        axes[1, 0].set_ylabel("cooperación (entrenamiento)")
        fig.suptitle("Exp. 6: Q vs Q (joint) según calendario de epsilon; línea roja = epsilon llega al mínimo",
                     fontsize=9)
        fig.tight_layout()
        fig.savefig(out / "exp6_epsilon.png", dpi=150)
        plt.close(fig)


# =============================
# 9. PUNTO DE ENTRADA
# =============================
def main():
    ap = argparse.ArgumentParser(description="Q-learning en el dilema del prisionero iterado")
    ap.add_argument("--quick", action="store_true", help="versión rápida (menos semillas y pasos)")
    ap.add_argument("--seeds", type=int, help="número de semillas por configuración")
    ap.add_argument("--steps", type=int, help="rondas de entrenamiento")
    ap.add_argument("--out", default="resultados", help="carpeta de salida (CSV y figuras)")
    ap.add_argument("--solo-exp6", action="store_true", help="ejecuta solo el Exp. 6 (barrido de epsilon)")
    args = ap.parse_args()

    cfg = Config()
    if args.quick:
        cfg.n_semillas, cfg.pasos_train = 5, 15_000
    if args.seeds:
        cfg.n_semillas = args.seeds
    if args.steps:
        cfg.pasos_train = args.steps

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    print(f"Pagos: T={T}, R={R}, P={P}, S={S} | alpha={cfg.alpha} | "
          f"eps: {cfg.eps_ini}->{cfg.eps_min} | pasos={cfg.pasos_train} | semillas={cfg.n_semillas}")

    if args.solo_exp6:
        exp6_barrido_epsilon(cfg, out, plt)
    else:
        exp1_barrido_gamma_memoria(cfg, out, plt)
        exp2_oponentes(cfg, out)
        exp3_umbral_vs_tft(cfg, out, plt)
        exp4_politicas(cfg, out)
        exp5_curva_aprendizaje(cfg, out, plt)
        exp6_barrido_epsilon(cfg, out, plt)
    print(f"\nResultados guardados en: {out.resolve()}")


if __name__ == "__main__":
    main()