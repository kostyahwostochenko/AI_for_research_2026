# -*- coding: utf-8 -*-
"""
Точка Хопфа (порог пульсаций) горелочного водородно-воздушного пламени
по стационарным решениям Cantera.

Запуск: F5 в Spyder или по ячейкам. В той же папке должны лежать
cantera_hopf.py и файл механизма (по умолчанию Warnatz.yaml).

Печатаются критический расход m_c, отношение m_c/m_ad и частота f_c;
строятся Re(lambda)(m), f(m) и форма критической моды.
"""

# %% 0. Импорт
import os
import sys
import time
import importlib

try:
    HERE = os.path.dirname(os.path.abspath(__file__))
except NameError:                        # ячейка запущена без __file__
    HERE = os.getcwd()
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import numpy as np
import matplotlib.pyplot as plt
import cantera as ct
import cantera_hopf
importlib.reload(cantera_hopf)
import cantera_hopf as ch

print('Cantera', ct.__version__)


# %% 1. Параметры задачи
MECH = os.path.join(HERE, 'Warnatz.yaml')   # или 'h2o2.yaml' из поставки Cantera
PHI = 4.0                        # коэффициент избытка топлива
FUEL = 'H2'
OXIDIZER = 'O2:1.0, N2:3.76'     # воздух
T_BURNER = 300.0                 # температура смеси и поверхности горелки, K
P = ct.one_atm                   # давление, Па
WIDTH = 0.01                     # длина расчётной области, м

# --- общая сетка: объединение адаптивных сеток Cantera при этих m/m_ad ---
GRID_M_FRAC = (0.75, 0.55, 0.40)
GRID_REFINE = (2.0, 0.05, 0.08)  # ratio, slope, curve (мельче -> точнее и дольше)

# --- поиск точки Хопфа (расходы -- в долях m_ad) ---
M_START_FRAC = 0.75              # старт марша, режим должен быть устойчивым
DM_FRAC = -0.04                  # шаг марша (знак -- направление)
M_MIN_FRAC = 0.20                # дальше этого не идти
SHIFTS_HZ = (0, 500, 1000, 1500, 2000, 3000, 4000)  # где искать пару, Гц; шаг сдвигов --
                         # не больше ~f_c: при f_c ~ 50-300 Гц (H2, phi ~ 1.1) нужны
                         # (0, 50, 100, 150, 200, 300, 500, 1000)
JAC_REL = 1e-5           # шаг разностного якобиана (см. cantera_hopf.JAC_REL)
FMIN_HZ = 20.0           # моды медленнее считаются вещественными; << ожидаемой f_c
                         # (для H2 1-2 кГц годится 20 Гц, для CH4 нужно ~2 Гц)
XTOL = 1e-7              # относительная точность m_c в методе Брента
DERIV_REL = 1e-3         # шаг разности для d lambda/dm, доля m_c
                         # (CH4/GRI-3.0: шум Re lambda ~1e-2 1/с, там XTOL = 1e-4 и
                         #  DERIV_REL = 1e-2 -- см. раздел 6 описания)

# --- параллельные процессы (результат от их числа не зависит) ---
N_WORKERS = None         # None -- по числу ядер (не больше 8); 1 -- всё последовательно

# --- дополнительные проверки ---
GRID_CHECK = True       # повторить на более мелких сетках (оценка погрешности)
N_HALVE = 2             # число удвоений: 1 -> N, 2N-1;  2 -> ещё и 4N-3 узлов
GRID_BRACKET = True     # на мелкой сетке искать сразу в вилке около ожидаемого m_c
                        # (без марша от M_START_FRAC); нет смены знака -- обычный марш
BRACKET_HALF_REL = 0.1   # полуширина этой вилки, доля ожидаемого m_c (не меньше 2 его сдвигов)
COMPARE_PSEUDO = False   # то же с вспомогательной матрицей Cantera (для сравнения)


ch.JAC_REL = JAC_REL
ch.set_workers(N_WORKERS)
ch.start_workers()       # процессы стартуют, пока считаются m_ad и сетка


# %% 2. Адиабатический расход m_ad = rho_u * S_L
t0 = time.time()
m_ad, S_L = ch.adiabatic_mass_flux(MECH, PHI, FUEL, OXIDIZER, T_BURNER, P)
print('S_L = %.4f м/с,  m_ad = %.5f кг/(м^2 с)' % (S_L, m_ad))


# %% 3. Общая сетка и пламя на ней
grid, profile = ch.merged_grid(MECH, PHI, FUEL, OXIDIZER, T_BURNER, P,
                               [r * m_ad for r in GRID_M_FRAC], WIDTH,
                               refine=GRID_REFINE, m_profile=M_START_FRAC * m_ad)
flame = ch.fixed_grid_flame(MECH, PHI, FUEL, OXIDIZER, T_BURNER, P,
                            M_START_FRAC * m_ad, grid, profile)


# %% 4. Поиск точки Хопфа
search = ch.HopfSearch(flame, shifts_hz=SHIFTS_HZ, fmin_hz=FMIN_HZ)
res = search.find(m_start=M_START_FRAC * m_ad, dm=DM_FRAC * m_ad,
                  m_min=M_MIN_FRAC * m_ad, m_ad=m_ad,
                  xtol=XTOL, deriv_rel=DERIV_REL)

dRe_dm = res.dlam_dm.real
df_dm = res.dlam_dm.imag / (2 * np.pi)
print()
print('=' * 60)
print('  H2/воздух, phi = %g, T0 = %g K, %d узлов' % (PHI, T_BURNER, len(grid)))
print('  адиабатический расход  m_ad = %.5f кг/(м^2 с)' % m_ad)
print('  критический расход     m_c  = %.5f кг/(м^2 с)' % res.mdot_c)
print('                         m_c/m_ad = %.4f' % res.ratio)
print('  частота пульсаций      f_c  = %.1f Гц' % res.f_c)
print('  период                 T_c  = %.4f мс' % (1e3 * res.period_c))
print('  dRe(lambda)/dm = %.4g 1/с на кг/(м^2 с),  df/dm = %.4g Гц на кг/(м^2 с)'
      % (dRe_dm, df_dm))
if res.real_max:
    print('  самое правое вещественное lambda на марше: %.4g 1/с'
          % max(r for _, r in res.real_max))
print('  время расчёта: %.1f с  (%d вычислений стационара, процессов: %d)'
      % (time.time() - t0, len(search.cache), ch.n_workers()))
print('=' * 60)


# %% 5. Графики: спектр вдоль марша и форма критической моды
mm = np.array([m for m, _ in res.march]) / m_ad
lam = np.array([l for _, l in res.march])

fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
ax[0].plot(mm, lam.real, 'o-')
ax[0].axhline(0, color='k', lw=0.8)
ax[0].axvline(res.ratio, color='r', ls='--', lw=0.8)
ax[0].set_xlabel('m / m_ad')
ax[0].set_ylabel('Re λ, 1/с')
ax[0].set_title('Инкремент критической пары')

ax[1].plot(mm, lam.imag / (2 * np.pi), 'o-')
ax[1].axvline(res.ratio, color='r', ls='--', lw=0.8)
ax[1].set_xlabel('m / m_ad')
ax[1].set_ylabel('f, Гц')
ax[1].set_title('Частота')

st = search.st
X = res.x_c.reshape(st.npts, st.nv)
V = res.v_c.reshape(st.npts, st.nv)
dT = V[:, st.iT] / V[np.argmax(np.abs(V[:, st.iT])), st.iT]
xmm = 1e3 * res.grid
mask = np.abs(dT) > 1e-3
xmax = xmm[mask].max() if mask.any() else xmm[-1]
ax[2].plot(xmm, np.abs(dT), label='|δT| (норм.)')
ax[2].plot(xmm, np.unwrap(np.angle(dT)) / np.pi, label='фаза δT / π')
ax[2].set_xlim(0, min(1.2 * xmax, xmm[-1]))
ax[2].set_xlabel('x, мм')
ax2 = ax[2].twinx()
ax2.plot(xmm, X[:, st.iT], 'k:', label='T, K')
ax2.set_ylabel('T, K')
ax[2].legend(loc='upper left', fontsize=8)
ax[2].set_title('Критическая мода при m_c')
fig.tight_layout()
plt.show()


# %% 6. Проверка по сетке: последовательные удвоения
if GRID_CHECK:
    t1 = time.time()
    results, g = [res], grid
    print()
    print('Сетка %4d узлов: m_c/m_ad = %.4f, f_c = %.1f Гц' % (len(g), res.ratio, res.f_c))
    for _ in range(N_HALVE):
        g = ch.halve_grid(g)
        fl = ch.fixed_grid_flame(MECH, PHI, FUEL, OXIDIZER, T_BURNER, P,
                                 M_START_FRAC * m_ad, g, profile)
        bracket = None
        if GRID_BRACKET:
            # ожидаемое m_c/m_ad на новой сетке: при двух прежних сетках --
            # экстраполяция с p = 1 (сдвиг вдвое меньше прежнего), иначе прежнее значение
            r = [q.ratio for q in results]
            shift = (r[-1] - r[-2]) / 2 if len(r) >= 2 else 0.0
            guess = r[-1] + shift
            half = max(BRACKET_HALF_REL * guess, 2 * abs(shift))
            bracket = ((guess - half) * m_ad, (guess + half) * m_ad)
        results.append(ch.HopfSearch(fl, shifts_hz=SHIFTS_HZ, fmin_hz=FMIN_HZ,
                                     verbose=False).find(
            m_start=M_START_FRAC * m_ad, dm=DM_FRAC * m_ad,
            m_min=M_MIN_FRAC * m_ad, m_ad=m_ad, bracket=bracket,
            xtol=XTOL, deriv_rel=DERIV_REL))
        print('Сетка %4d узлов: m_c/m_ad = %.4f, f_c = %.1f Гц'
              % (len(g), results[-1].ratio, results[-1].f_c))
        del fl                   # пламя удаляется сразу, его ct.Solution -- в ячейке 8
    # схема Cantera для конвекции первого порядка -> экстраполяция Ричардсона p=1:
    # Q* ~ 2 Q(h/2) - Q(h), по двум самым мелким сеткам
    a, b = results[-2], results[-1]
    print('Экстраполяция:    m_c/m_ad ~ %.4f, f_c ~ %.1f Гц   (%.1f с)'
          % (2 * b.ratio - a.ratio, 2 * b.f_c - a.f_c, time.time() - t1))
    print('Оценка погрешности по сетке: m_c/m_ad +- %.1e, f_c +- %.2g Гц'
          % (abs(b.ratio - a.ratio), abs(b.f_c - a.f_c)))
    if len(results) >= 3:
        # наблюдаемый порядок схемы; должен быть около 1, иначе сетки ещё грубые.
        # Считается только при монотонной сходимости (разности одного знака и
        # убывают), иначе nan: разности определяют члены высшего порядка
        # (так у m_c при phi ~ 6, раздел 10 описания)
        def order(q1, q2, q3):
            d1, d2 = q2 - q1, q3 - q2
            return np.log2(d1 / d2) if d1 * d2 > 0 and abs(d2) < abs(d1) else float('nan')
        r1, r2, r3 = (r.ratio for r in results[-3:])
        f1, f2, f3 = (r.f_c for r in results[-3:])
        print('Наблюдаемый порядок: p = %.2f (по m_c), %.2f (по f_c)'
              % (order(r1, r2, r3), order(f1, f2, f3)))


# %% 7. Для сравнения: вспомогательная матрица Cantera вместо физической
# Неразрывность в ней мгновенная, поэтому и m_c, и f_c получаются другими.
if COMPARE_PSEUDO:
    res_ps = ch.HopfSearch(flame, shifts_hz=SHIFTS_HZ, kind='cantera',
                           fmin_hz=FMIN_HZ, verbose=False).find(
        m_start=M_START_FRAC * m_ad, dm=DM_FRAC * m_ad,
        m_min=M_MIN_FRAC * m_ad, m_ad=m_ad,
                  xtol=XTOL, deriv_rel=DERIV_REL)
    print()
    print('Физическая матрица M:       m_c/m_ad = %.4f, f_c = %.1f Гц'
          % (res.ratio, res.f_c))
    print('Вспомогательная M Cantera:  m_c/m_ad = %.4f, f_c = %.1f Гц  (не физично)'
          % (res_ps.ratio, res_ps.f_c))


# %% 8. Освободить память
# Процессы-исполнители останавливаются (без этой ячейки -- сами после
# ch.IDLE_SHUTDOWN_S секунд простоя), а ненужные объекты Cantera удаляются
# сборщиком циклов: ct.Solution в Cantera 3.x входит в цикл ссылок, и del его
# не удаляет. Переменные сценария (flame, search, res, ...) остаются.
ch.shutdown_workers()
ch.free_memory()
