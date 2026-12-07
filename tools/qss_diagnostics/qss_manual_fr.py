"""
Ручной разбор балансов радикалов в свободном пламени H2-воздух (механизм Warnatz).

Версия 2: прямые и обратные реакции отдельно. Нумерация как в таблице:
нечётные — прямые, чётные — соответствующие обратные. R[n] — скорость реакции n
(кмоль/(м3 с)) вдоль пламени, например R[2] / R[1] — отношение обратной к прямой.

Статистика считается отдельно в двух зонах: «пламя» (подогрев + зона реакции,
пока тепловыделение >= 10 % максимума) и «за фронтом» (дальше, где быстрые
реакции выходят на частичное равновесие и обратные реакции важны по определению).

Для каждого радикала печатается:
  eta            — индикатор QSS по результирующим скоростям, как в версии 1;
  c_QSS/c - 1    — ошибка QSS-концентрации: из баланса P = C1 r + C2 r^2
                   (C1, C2 — расход первого и второго порядка по веществу)
                   находится r = c_QSS/c при «замороженных» остальных веществах;
                   то же для набора KEEP (реакции редуцированной модели,
                   в таблицах они отмечены «+»);
  доля, %        — доля реакции в производстве (+) или расходе (-) в зоне пламени;
  макс. лок., %  — максимум |вклад| / max(P, C) в каждой зоне (≈ относительное
                   изменение c_QSS, если реакцию отбросить) и T, где он достигается.
В конце — сводка по обратным реакциям. Как её читать:
  доля обратной мала в обеих зонах       -> обратную можно отбросить;
  обратная велика, а пара целиком мала   -> пара близка к равновесию и почти
                                            не влияет: можно отбросить обе;
  велики и обратная, и пара              -> оставлять обе.
"""
import numpy as np
import cantera as ct
import matplotlib.pyplot as plt

# Реакции редуцированной модели (None — не проверять). Сейчас — серые из таблицы.
#KEEP = {1, 3, 5, 6, 9, 15, 17, 19, 21, 23, 25}
KEEP = {1, 2, 3, 4, 5, 6, 7, 8, 17, 23, 25}

# ============================================================ 1. Пламя
gas = ct.Solution("Warnatz.yaml")
gas.TP = 300.0, ct.one_atm
gas.set_equivalence_ratio(0.7, "H2", "O2:1.0, N2:3.76")
flame = ct.FreeFlame(gas, width=0.02)
flame.set_refine_criteria(ratio=3, slope=0.03, curve=0.06)
flame.solve(loglevel=0, auto=True)

x, T = flame.grid, flame.T
Qf, Qr = flame.forward_rates_of_progress, flame.reverse_rates_of_progress
hrr = flame.heat_release_rate
x0 = x[np.argmax(hrr)]
i_end = np.flatnonzero(hrr >= 0.1 * hrr.max())[-1]
FLAME = np.arange(len(x)) <= i_end           # подогрев + зона реакции
POST = ~FLAME                                # за фронтом
print(f"S_L = {flame.velocity[0]:.3f} м/с,  T_b = {T[-1]:.0f} K,  "
      f"пламя: T < {T[i_end]:.0f} K, за фронтом: T > {T[i_end]:.0f} K")

# ============================================================ 2. Реакции
R, EQ = {}, {}
for n, rate, eq in [
    (1,  Qf[0],  "O2 + H -> OH + O"),          (2,  Qr[0],  "OH + O -> O2 + H"),
    (3,  Qf[1],  "H2 + O -> OH + H"),          (4,  Qr[1],  "OH + H -> H2 + O"),
    (5,  Qf[2],  "H2 + OH -> H2O + H"),        (6,  Qr[2],  "H2O + H -> H2 + OH"),
    (7,  Qf[3],  "OH + OH -> H2O + O"),        (8,  Qr[3],  "H2O + O -> OH + OH"),
    (9,  Qf[4],  "H + H + M' -> H2 + M'"),     (10, Qr[4],  "H2 + M' -> H + H + M'"),
    (11, Qf[5],  "H + OH + M' -> H2O + M'"),   (12, Qr[5],  "H2O + M' -> H + OH + M'"),
    (13, Qf[6],  "O + O + M' -> O2 + M'"),     (14, Qr[6],  "O2 + M' -> O + O + M'"),
    (15, Qf[7],  "H + O2 + M' -> HO2 + M'"),   (16, Qr[7],  "HO2 + M' -> H + O2 + M'"),
    (17, Qf[8],  "HO2 + H -> OH + OH"),        (18, Qr[8],  "OH + OH -> HO2 + H"),
    (19, Qf[9],  "HO2 + H -> H2 + O2"),        (20, Qr[9],  "H2 + O2 -> HO2 + H"),
    (21, Qf[10], "HO2 + H -> H2O + O"),        (22, Qr[10], "H2O + O -> HO2 + H"),
    (23, Qf[11], "HO2 + O -> OH + O2"),        (24, Qr[11], "OH + O2 -> HO2 + O"),
    (25, Qf[12], "HO2 + OH -> H2O + O2"),      (26, Qr[12], "H2O + O2 -> HO2 + OH"),
    (27, Qf[13], "HO2 + HO2 -> H2O2 + O2"),    (28, Qr[13], "H2O2 + O2 -> HO2 + HO2"),
    (29, Qf[14], "OH + OH + M' -> H2O2 + M'"), (30, Qr[14], "H2O2 + M' -> OH + OH + M'"),
    (31, Qf[15], "H2O2 + H -> H2 + HO2"),      (32, Qr[15], "H2 + HO2 -> H2O2 + H"),
    (33, Qf[16], "H2O2 + H -> H2O + OH"),      (34, Qr[16], "H2O + OH -> H2O2 + H"),
    (35, Qf[17], "H2O2 + O -> OH + HO2"),      (36, Qr[17], "OH + HO2 -> H2O2 + O"),
    (37, Qf[18], "H2O2 + OH -> H2O + HO2"),    (38, Qr[18], "H2O + HO2 -> H2O2 + OH"),
]:
    R[n], EQ[n] = rate, eq

# ============================================================ 3. Балансы радикалов
# номер реакции: стехиометрический коэффициент вещества (+ образуется, - расходуется);
# пара «прямая, обратная» — в одной строке.
balances = {
    "H": {
        1: -1,   2: +1,
        3: +1,   4: -1,
        5: +1,   6: -1,
        9: -2,  10: +2,
        11: -1, 12: +1,
        15: -1, 16: +1,
        17: -1, 18: +1,
        19: -1, 20: +1,
        21: -1, 22: +1,
        31: -1, 32: +1,
        33: -1, 34: +1,
    },
    "O": {
        1: +1,   2: -1,
        3: -1,   4: +1,
        7: +1,   8: -1,
        13: -2, 14: +2,
        21: +1, 22: -1,
        23: -1, 24: +1,
        35: -1, 36: +1,
    },
    "OH": {
        1: +1,   2: -1,
        3: +1,   4: -1,
        5: -1,   6: +1,
        7: -2,   8: +2,
        11: -1, 12: +1,
        17: +2, 18: -2,
        23: +1, 24: -1,
        25: -1, 26: +1,
        29: -2, 30: +2,
        33: +1, 34: -1,
        35: +1, 36: -1,
        37: -1, 38: +1,
    },
    "HO2": {
        15: +1, 16: -1,
        17: -1, 18: +1,
        19: -1, 20: +1,
        21: -1, 22: +1,
        23: -1, 24: +1,
        25: -1, 26: +1,
        27: -2, 28: +2,
        31: +1, 32: -1,
        35: +1, 36: -1,
        37: +1, 38: -1,
    },
    "H2O2": {
        27: +1, 28: -1,
        29: +1, 30: -1,
        31: -1, 32: +1,
        33: -1, 34: +1,
        35: -1, 36: +1,
        37: -1, 38: +1,
    },
}


# ============================================================ 4. Анализ
def integral(f, zone):
    f = np.where(zone, f, 0.0)
    return np.sum(0.5 * (f[1:] + f[:-1]) * np.diff(x))


def stats(sp):
    terms = {n: c * R[n] for n, c in balances[sp].items()}
    P = sum(np.maximum(t, 0) for t in terms.values())
    C = sum(np.maximum(-t, 0) for t in terms.values())
    act = np.maximum(P, C) + 1e-300
    # где вещество заметно реагирует, отдельно в каждой зоне
    on = {z: zone & (act > 1e-2 * act[zone].max()) for z, zone in (("F", FLAME), ("P", POST))}
    return terms, P, C, act, on


def qss_ratio(sp, use):
    """r = c_QSS / c из P = C1 r + C2 r^2 по реакциям из use."""
    coef = balances[sp]
    P = sum(c * R[n] for n, c in coef.items() if n in use and c > 0)
    C1 = sum(R[n] for n, c in coef.items() if n in use and c == -1)
    C2 = sum(2 * R[n] for n, c in coef.items() if n in use and c == -2)
    return 2 * P / (C1 + np.sqrt(C1 ** 2 + 4 * C2 * P) + 1e-300)


def peak(f, mask):
    """Максимум f на маске и температура, где он достигается."""
    i = np.argmax(np.where(mask, f, -np.inf))
    return f[i], T[i]


def analyze(sp):
    terms, P, C, act, on = stats(sp)
    net = {}                                   # прямая + обратная -> результирующая
    for n, t in terms.items():
        net[(n + 1) // 2] = net.get((n + 1) // 2, 0) + t
    act_net = np.maximum(sum(np.maximum(t, 0) for t in net.values()),
                         sum(np.maximum(-t, 0) for t in net.values()))
    all_x = np.ones_like(x, dtype=bool)
    print(f"\n=== {sp}:  eta = {integral(abs(P - C), all_x) / integral(act_net, all_x):.3f}")
    omega = flame.net_production_rates[gas.species_index(sp)]
    miss = abs(omega - (P - C)) / act
    if miss.max() > 1e-6:
        print(f"    не учтено до {100 * miss.max():.1f} % баланса (закомментированы реакции?)")
    for name, use in (("все реакции", balances[sp]), ("KEEP", KEEP)):
        if use is None:
            continue
        if not any(n in use for n in balances[sp]):
            print(f"    в {name} нет реакций с {sp}")
            continue
        e = abs(qss_ratio(sp, use) - 1)
        eF, TF = peak(e, on["F"])
        eP, TP = peak(e, on["P"])
        mean = integral(e * act, on["F"]) / integral(act, on["F"])
        print(f"    c_QSS/c - 1 ({name}):  в пламени средн. {100 * mean:.1f} %, макс. {100 * eF:.0f} % "
              f"(T = {TF:.0f} K);  за фронтом макс. {100 * eP:.1f} % (T = {TP:.0f} K)")

    print("   N  реакция                      доля,%   макс.лок.,%: в пламени (T, K)  за фронтом")
    for n in sorted(terms):
        t = terms[n]
        total = P if balances[sp][n] > 0 else -C
        share = 100 * integral(t, FLAME) / abs(integral(total, FLAME))
        lF, TF = peak(abs(t) / act, on["F"])
        lP, _ = peak(abs(t) / act, on["P"])
        mark = "+" if KEEP is not None and n in KEEP else " "
        print(f"{mark}{n:>3}  {EQ[n]:<27}{share:+8.1f}{100 * lF:13.1f} ({TF:4.0f}){100 * lP:13.1f}")


def reverse_summary():
    """Для каждой пары: макс. отношение обратной к прямой в пламени, макс. локальная доля
    обратной реакции и пары целиком (прямая + обратная) в балансах радикалов."""
    S = {sp: stats(sp) for sp in balances}
    print("\n=== Обратные реакции (доли — максимальные локальные доли в балансах радикалов)")
    print(" пара  обр./прям.          обратная реакция:                  пара целиком (net):")
    print("       в пламени           в пламени            за фронтом    в пламени    за фронтом")
    for p in range(1, 20):
        nf, nr = 2 * p - 1, 2 * p
        fwd_on = FLAME & (R[nf] > 1e-2 * R[nf][FLAME].max())
        ratio, Tr = peak(R[nr] / (R[nf] + 1e-300), fwd_on)
        best = {}                                  # (зона, что) -> (доля, вещество, T)
        for sp, (terms, P, C, act, on) in S.items():
            if nr not in terms:
                continue
            for what, f in (("r", abs(terms[nr])), ("net", abs(terms.get(nf, 0) + terms[nr]))):
                for z in "FP":
                    v, Tv = peak(f / act, on[z])
                    if v > best.get((z, what), (-1,))[0]:
                        best[(z, what)] = (v, sp, Tv)
        rF, rP, nF, nP = (best.get(k, (0.0, "-", 0.0)) for k in (("F", "r"), ("P", "r"), ("F", "net"), ("P", "net")))
        mark = "+" if KEEP is not None and nr in KEEP else " "
        print(f"{mark}{nf:>2}/{nr:<3}{ratio:7.3f} ({Tr:4.0f} K)   "
              f"{100 * rF[0]:5.1f} % ({rF[1]:>4}, {rF[2]:4.0f} K)  {100 * rP[0]:5.1f} % ({rP[1]:>4})  "
              f"{100 * nF[0]:5.1f} % ({nF[1]:>4})  {100 * nP[0]:5.1f} % ({nP[1]:>4})")


'''
def plot(sp, xlim=(-0.5, 1.5)):
    """Вклады реакций в баланс: прямые — сплошные, обратные — штриховые, пара — один цвет."""
    xm = (x - x0) * 1e3
    pairs = sorted({(n + 1) // 2 for n in balances[sp]})
    plt.figure(figsize=(8, 4.5))
    for n, c in balances[sp].items():
        k = pairs.index((n + 1) // 2)                 # свой цвет для каждой пары
        plt.plot(xm, c * R[n], "-" if n % 2 else "--", color=plt.cm.tab20((2 * k) % 20 + (2 * k) // 20),
                 label=f"R{n}")
    plt.axhline(0, color="k", lw=0.5)
    plt.xlim(*xlim)
    plt.xlabel("x - x(max HRR), мм")
    plt.ylabel("кмоль/(м3 с)")
    plt.title(f"Баланс {sp}")
    plt.legend(fontsize=7, ncol=3)
    plt.tight_layout()
'''

def plot(sp, xlim=(-0.5, 1.5), use=None):
    """Вклады реакций в баланс: прямые — сплошные, обратные — штриховые, пара — один цвет.
    Чёрным — QSS-соотношение: сумма всех вкладов (P - C), которая при QSS должна быть ≈ 0.
    use — набор реакций для суммы (например, KEEP); None — все реакции баланса."""
    xm = (x - x0) * 1e3
    pairs = sorted({(n + 1) // 2 for n in balances[sp]})
    plt.figure(figsize=(8, 4.5))
    for n, c in balances[sp].items():
        k = pairs.index((n + 1) // 2)                 # свой цвет для каждой пары
        plt.plot(xm, c * R[n], "-" if n % 2 else "--", color=plt.cm.tab20((2 * k) % 20 + (2 * k) // 20),
                 label=f"R{n}")

    # QSS-соотношение: сумма всех реакций с их стехиометрическими коэффициентами
    total = sum(c * R[n] for n, c in balances[sp].items())
    plt.plot(xm, total, "-", color="k", lw=2.0, zorder=10, label="Σ (все)")
    if use is not None:
        total_use = sum(c * R[n] for n, c in balances[sp].items() if n in use)
        plt.plot(xm, total_use, ":", color="k", lw=2.0, zorder=10, label="Σ (KEEP)")

    plt.axhline(0, color="k", lw=0.5)
    plt.xlim(*xlim)
    plt.xlabel("x - x(max HRR), мм")
    plt.ylabel("кмоль/(м3 с)")
    plt.title(f"Баланс {sp}")
    plt.legend(fontsize=7, ncol=3)
    plt.tight_layout()


for sp in balances:
    analyze(sp)
reverse_summary()

plot("O")
#plot("HO2", use=KEEP)    # плюс сумма только по реакциям редуцированной модели

#plt.plot(x, R[3] + 2*R[5])
#plt.plot(x, 2*R[1])
#plt.show()
