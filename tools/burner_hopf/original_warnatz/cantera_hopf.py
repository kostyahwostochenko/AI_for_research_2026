# -*- coding: utf-8 -*-
"""
Надстройка над Cantera: точка Хопфа (порог пульсаций) горелочного пламени.

Стационарные решения, невязку F(x), разностную схему и граничные условия
даёт Cantera (BurnerFlame). Надстройка добавляет только то, чего в Cantera нет:

  * якобиан J = dF/dx стационарной невязки Cantera -- центральными
    разностями с раскраской (Cantera хранит свой якобиан внутри, но из
    Python его не достать);
  * физическую матрицу масс M. Время в Cantera вспомогательное: неразрывность
    там мгновенная (rho*u = const по x). В настоящей задаче в ней есть
    d(rho)/dt, и именно его надстройка добавляет в строки неразрывности;
  * собственные числа задачи  J v = lambda M v  вблизи мнимой оси
    (сдвиг с обращением, несколько сдвигов вдоль мнимой оси);
  * марш по расходу, вилку по знаку Re(lambda) и метод Брента.

Ускорение (задача, схема и допуски прежние; см. описание, разделы 6, 8, 9):
  * якобиан: в группе раскраски меняется одна компонента, а не весь вектор,
    сборка векторизована -- матрица J совпадает с прежней бит в бит;
  * polish: хорда с LU якобиана ближайшего уже посчитанного m -- один якобиан
    на вычисление вместо двух; при медленной сходимости -- прежняя схема;
  * концы вилки Брента берутся из марша, а не считаются второй раз;
  * ARPACK стартует с фиксированного вектора: спектр не зависит от истории
    вызовов, последовательный и параллельный расчёты совпадают бит в бит;
  * параллельно, в процессах: сдвиги глобального поиска и (у больших задач)
    группы якобиана. Число процессов -- set_workers(n), 1 = последовательно;
  * память: процессы останавливаются после IDLE_SHUTDOWN_S секунд простоя и
    при повторном импорте модуля (в т. ч. User Module Reloader в Spyder);
    free_memory() удаляет объекты Cantera, которые не удаляет del (ct.Solution
    в Cantera 3.x входит в цикл ссылок).

Исходная версия проверена на Cantera 3.1 и 3.2, ускоренная -- на 3.2.0.
"""
__version__ = '2.3'

import gc
import os
import sys
import ctypes
import atexit
import signal
import pickle
import hashlib
import warnings
import threading
import contextlib
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.optimize import brentq
import cantera as ct


# ====================================================================
#  Параллельные процессы и память
# ====================================================================
# Число процессов: None или 0 -- по числу ядер (os.cpu_count()), но не больше
# AUTO_MAX_WORKERS; 1 -- без параллелизма. Меняется через set_workers().
N_WORKERS = None
# Предел при N_WORKERS = None. Процесс с numpy, scipy и cantera занимает ~90 МБ
# (Linux), в Windows больше; у глобального поиска всего len(shifts_hz) заданий
# (H2 -- 7, CH4 -- 5), больше процессов нужно только якобиану больших задач.
AUTO_MAX_WORKERS = 8
# Якобиан раздаётся процессам, только если неизвестных не меньше этого числа:
# у H2 на 157 узлах (n = 1727) якобиан занимает ~25 мс, и пересылка съела бы выигрыш.
JAC_PARALLEL_MIN_N = 3000
# Пламя считается погасшим, если T_max < T горелки + EXTINCT_DT
EXTINCT_DT = 200.0
# Процессы останавливаются сами, если столько секунд не было заданий
# (None или 0 -- держать до shutdown_workers() или выхода из Python).
IDLE_SHUTDOWN_S = 60.0

# Реестр пулов на весь процесс Python. Он хранится в модуле sys, а не здесь:
# Spyder (User Module Reloader) перед каждым запуском сценария удаляет этот
# модуль из sys.modules, и новая копия модуля не знала бы о пуле прежней --
# процессы каждого запуска оставались бы в памяти до перезапуска ядра.
_REG = sys.__dict__.setdefault('_cantera_hopf_registry', {'pools': [], 'atexit': False})


def _close_pool(pool):
    try:
        pool.shutdown(wait=False, cancel_futures=True)
    except TypeError:                    # Python < 3.9
        pool.shutdown(wait=False)
    except Exception:
        pass


def _close_registered_pools(reg=_REG):
    while reg['pools']:
        _close_pool(reg['pools'].pop())


_close_registered_pools()                # пулы прежних копий модуля (reload, UMR)
if not _REG['atexit']:
    atexit.register(_close_registered_pools)
    _REG['atexit'] = True

_POOL = None
_POOL_N = 0
_PAR_DISABLED = set()                    # части, где параллельный расчёт отказал
_LOCK = threading.RLock()
_BUSY = 0                                # сколько вызовов _pmap ждут результатов
_TIMER = None                            # таймер остановки простаивающих процессов


def set_workers(n=None):
    """Число процессов для параллельных частей (None/0 -- по числу ядер, 1 -- нет)."""
    global N_WORKERS
    if n != N_WORKERS:
        shutdown_workers()
    N_WORKERS = n
    _PAR_DISABLED.clear()


def n_workers():
    n = N_WORKERS
    if not n or n < 1:
        n = min(os.cpu_count() or 1, AUTO_MAX_WORKERS)
    return max(1, min(int(n), 61))       # 61 -- предел ProcessPoolExecutor в Windows


def shutdown_workers():
    """Остановить процессы и освободить их память.

    Сама вызывается после IDLE_SHUTDOWN_S секунд простоя, при повторном
    импорте модуля и при выходе из Python. Следующий параллельный расчёт
    запустит процессы заново (~1-2 с).
    """
    global _POOL, _POOL_N, _TIMER
    with _LOCK:
        if _TIMER is not None:
            _TIMER.cancel()
            _TIMER = None
        if _POOL is not None:
            if _POOL in _REG['pools']:
                _REG['pools'].remove(_POOL)
            _close_pool(_POOL)
        _POOL, _POOL_N = None, 0


def _idle_shutdown(pool):
    with _LOCK:
        if pool is _POOL and _BUSY == 0:
            shutdown_workers()


def _arm_idle_timer():
    """Перезапустить таймер остановки простаивающих процессов (под _LOCK)."""
    global _TIMER
    if _TIMER is not None:
        _TIMER.cancel()
        _TIMER = None
    if IDLE_SHUTDOWN_S and _POOL is not None and _BUSY == 0:
        _TIMER = threading.Timer(IDLE_SHUTDOWN_S, _idle_shutdown, args=(_POOL,))
        _TIMER.daemon = True
        _TIMER.start()


def free_memory():
    """Собрать циклический мусор и вернуть свободную память системе.

    ct.Solution в Cantera 3.x входит в цикл ссылок: замыкание assign_pointers
    из solutionbase._assign_Solution ссылается на сам объект. Поэтому
    `del gas` память не освобождает -- это делает только сборщик циклов, а
    в долгом сеансе (Spyder) он проходит по всем объектам редко. Пламя (Sim1D)
    циклов не образует и удаляется сразу, но его Solution остаётся до сборки.
    Возвращает число собранных объектов.
    """
    n = gc.collect()
    if sys.platform.startswith('linux'):
        try:                             # glibc: вернуть ОС свободные страницы кучи
            ctypes.CDLL('libc.so.6').malloc_trim(0)
        except Exception:
            pass
    return n


@contextlib.contextmanager
def _spawn_guard():
    """Порождение процессов так, чтобы они не выполняли запускающий сценарий.

    Процессы создаются методом 'spawn' (одинаково в Windows, Linux, macOS).
    При нём multiprocessing выполняет в дочернем процессе __main__ родителя,
    если у того есть __spec__ или __file__: сценарий без
    if __name__ == '__main__' (как hopf_h2.py в Spyder) повторил бы в каждом
    процессе весь расчёт. Задачи процессам -- функции этого модуля, __main__
    им не нужен, поэтому на время запуска он прячется. Заодно дочерним
    процессам ставится однопоточный BLAS: каждый занимает одно ядро.
    """
    main = sys.modules.get('__main__')
    d = getattr(main, '__dict__', None)
    saved = {}
    if d is not None:
        saved = {k: d[k] for k in ('__file__', '__spec__') if k in d}
        d.pop('__file__', None)
        d['__spec__'] = None
    env = {}
    for var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        env[var] = os.environ.get(var)
        os.environ[var] = '1'
    try:
        yield
    finally:
        if d is not None:
            d.pop('__file__', None)
            d.pop('__spec__', None)
            d.update(saved)
        for var, val in env.items():
            if val is None:
                os.environ.pop(var, None)
            else:
                os.environ[var] = val


def _worker_init():
    try:                                 # Ctrl+C прерывает главный процесс, а не исполнителей
        signal.signal(signal.SIGINT, signal.SIG_IGN)
    except Exception:
        pass
    warnings.simplefilter('ignore')


def _noop():
    return os.getpid()


def _get_pool():
    global _POOL, _POOL_N
    n = n_workers()
    if n <= 1 or 'all' in _PAR_DISABLED:
        return None
    with _LOCK:
        if _POOL is not None and (_POOL_N != n or _POOL not in _REG['pools']):
            shutdown_workers()           # другое число процессов или пул закрыт извне
        if _POOL is None:
            try:
                _POOL = ProcessPoolExecutor(max_workers=n, initializer=_worker_init,
                                            mp_context=multiprocessing.get_context('spawn'))
                _POOL_N = n
                _REG['pools'].append(_POOL)
            except Exception as e:
                _PAR_DISABLED.add('all')
                warnings.warn('процессы не созданы (%s: %s), расчёт последовательный'
                              % (type(e).__name__, e))
                return None
        return _POOL


def start_workers():
    """Запустить процессы заранее: импорт numpy/scipy/cantera в каждом ~1 с,
    и пусть он идёт, пока главный процесс считает m_ad и сетку."""
    with _LOCK:
        pool = _get_pool()
        if pool is None:
            return
        try:
            with _spawn_guard():
                for _ in range(_POOL_N):
                    pool.submit(_noop)
        except Exception:
            pass
        _arm_idle_timer()


def _pmap(feature, func, args_list, order=None):
    """[func(*a) for a in args_list] в процессах пула, результаты в исходном порядке.

    order -- порядок отправки (долгие задачи первыми). Возвращает None, если
    пула нет или расчёт в процессах не удался: тогда вызывающий считает сам,
    а эта часть (feature) до конца сеанса считается последовательно.
    """
    global _BUSY
    if feature in _PAR_DISABLED:
        return None
    with _LOCK:
        pool = _get_pool()
        if pool is None:
            return None
        _BUSY += 1
        if _TIMER is not None:
            _TIMER.cancel()
    idx = list(range(len(args_list))) if order is None else list(order)
    futs = {}
    try:
        with _spawn_guard():
            for i in idx:
                futs[i] = pool.submit(func, *args_list[i])
        return [futs[i].result() for i in range(len(args_list))]
    except Exception as e:
        _PAR_DISABLED.add(feature)
        if isinstance(e, BrokenProcessPool):
            shutdown_workers()
        warnings.warn('параллельный расчёт (%s) отключён: %s: %s; дальше последовательно'
                      % (feature, type(e).__name__, e))
        return None
    except BaseException:                # KeyboardInterrupt: не оставлять очередь
        for fu in futs.values():
            fu.cancel()
        raise
    finally:
        with _LOCK:
            _BUSY -= 1
            _arm_idle_timer()


# ====================================================================
#  Доступ к вектору состояния потоковой области
# ====================================================================
class FlameState:
    """Вектор состояния области 'flame' в виде x[j*nv + c].

    Для BurnerFlame это velocity, T и массовые доли. Служебные компоненты
    (spreadRate, Lambda, ...) Cantera 3.2 не даёт трогать, и они
    отбрасываются; в 3.1 они входят тривиальными уравнениями (дают
    бесконечные собственные числа) и на результат не влияют.
    """

    def __init__(self, flame):
        self.flame = flame
        self.dom = flame.flame
        self.gas = flame.gas
        # Cantera >= 3.2: Domain1D.values / set_values / residuals;
        # Cantera 3.0-3.1: Sim1D.profile / set_profile / work_value.
        self._new_api = hasattr(self.dom, 'set_values') and hasattr(self.dom, 'residuals')
        self.comps = []
        for name in self.dom.component_names:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    self._set1(name, self._get1(name))
                self.comps.append(name)
            except ct.CanteraError:
                pass                     # компонента не используется этим типом течения
        self.nv = len(self.comps)
        self.iu = self.comps.index('velocity')
        self.iT = self.comps.index('T')
        self.isp = np.array([self.comps.index(s) for s in self.gas.species_names])

    # --- доступ к одной компоненте (совместимость версий) ---
    def _get1(self, name):
        if self._new_api:
            return np.array(self.dom.values(name))
        return np.array(ct.Sim1D.profile(self.flame, self.dom, name))

    def _set1(self, name, v):
        if self._new_api:
            self.dom.set_values(name, v)
        else:
            z = np.array(self.dom.grid)
            ct.Sim1D.set_profile(self.flame, self.dom, name,
                                 (z - z[0]) / (z[-1] - z[0]), v)

    def _res1(self, name):
        if self._new_api:
            return np.array(self.dom.residuals(name))
        return np.array([ct.Sim1D.work_value(self.flame, self.dom, name, j)
                         for j in range(self.dom.n_points)])

    @property
    def npts(self):
        return self.dom.n_points

    @property
    def n(self):
        return self.nv * self.npts

    @property
    def grid(self):
        return np.array(self.dom.grid)

    def get(self):
        X = np.empty((self.npts, self.nv))
        for c, name in enumerate(self.comps):
            X[:, c] = self._get1(name)
        return X.ravel()

    def set(self, x):
        X = np.asarray(x).reshape(self.npts, self.nv)
        for c, name in enumerate(self.comps):
            self._set1(name, np.ascontiguousarray(X[:, c]))

    def set_comp(self, c, values):
        """Записать одну компоненту c (в узлах 0..npts-1), остальные не трогать."""
        self._set1(self.comps[c], np.ascontiguousarray(values))

    def eval_residual(self):
        """Невязка Cantera (rdt = 0) при текущем состоянии, массив (npts, nv)."""
        self.flame.eval(rdt=0.0)
        R = np.empty((self.npts, self.nv))
        for c, name in enumerate(self.comps):
            R[:, c] = self._res1(name)
        return R

    def residual(self, x=None):
        """Стационарная невязка Cantera F(x) (rdt = 0)."""
        if x is not None:
            self.set(x)
        return self.eval_residual().ravel()

    def scales(self, x):
        """Характерные масштабы компонент (для возмущений и норм)."""
        X = np.asarray(x).reshape(self.npts, self.nv)
        return 1e-2 * np.abs(X).max(axis=0) + 1e-14


# ====================================================================
#  То же пламя в процессе-исполнителе
# ====================================================================
# Объекты Cantera не передаются между процессами, поэтому исполнитель строит
# своё BurnerFlame. Состав на входе нужно получить тем же вычислением, что и в
# главном процессе: burner.Y проходит через мольные доли, и копия
# flame.burner.Y -> burner.Y у части смесей даёт разницу в последнем бите.
# Поэтому запоминается рецепт (аргументы _burner_flame), а совпадение
# проверяется в каждом задании: невязка исполнителя при том же x обязана
# совпасть с невязкой главного процесса бит в бит, иначе -- последовательный расчёт.
_RECIPES = {}                            # id(flame) -> (рецепт, сетка)
_WORKER_STATES = {}                      # в процессе-исполнителе: ключ -> FlameState


def flame_spec(flame):
    """Описание пламени для процессов-исполнителей (None, если рецепта нет)."""
    rec = _RECIPES.get(id(flame))
    grid = np.array(flame.grid)
    if rec is None or not np.array_equal(rec[1], grid):
        return None
    spec = dict(recipe=rec[0], grid=grid,
                transport=flame.transport_model,
                energy=bool(flame.energy_enabled),
                soret=bool(flame.soret_enabled),
                radiation=bool(flame.radiation_enabled))
    key = sorted((k, v.tobytes() if isinstance(v, np.ndarray) else v)
                 for k, v in spec.items())
    spec['key'] = hashlib.sha1(pickle.dumps(key)).hexdigest()
    return spec


def _worker_state(spec):
    st = _WORKER_STATES.get(spec['key'])
    if st is None:
        r = spec['recipe']
        f = _burner_flame(r['mech'], r['phi'], r['fuel'], r['oxidizer'], r['T'], r['P'],
                          0.0, grid=spec['grid'])
        if f.transport_model != spec['transport']:
            f.transport_model = spec['transport']
        f.energy_enabled = spec['energy']        # иначе уравнение энергии только в узле 0
        if spec['soret']:
            f.soret_enabled = True
        if spec['radiation']:
            f.radiation_enabled = True
        st = FlameState(f)
        if len(_WORKER_STATES) >= 4:
            _WORKER_STATES.clear()
            gc.collect()                 # Solution прежних пламён -- в циклах ссылок
        _WORKER_STATES[spec['key']] = st
    return st


# ====================================================================
#  Якобиан, матрица масс, Ньютон
# ====================================================================
# Относительный шаг разностного якобиана. Компромисс двух ошибок:
#  - смещение от ошибки аппроксимации ~ rel^2, растёт на мелких сетках
#    примерно как 1/h^2 (H2: x4 на каждое удвоение; на 2513 узлах при 3e-5
#    f завышена на 0.18 Гц, что заметно искажает порядок сходимости по сетке);
#  - шум от округления ~ eps/rel (CH4/GRI-3.0: при 1e-6 разброс Re(lambda)
#    до 0.1 1/с, при 1e-5 ~3e-3 1/с).
# 1e-5 приемлемо в обоих случаях; при сомнениях сравните результат при двух rel.
JAC_REL = 1e-5


def _group_diff(st, X0, c, p, floor_c, rel):
    """Группа раскраски (c, p): компонента c в узлах j = p, p+3, ...

    Возвращает (h, F(x + h) - F(x - h)). Арифметика та же, что в исходной
    версии (x0 + h, затем -2h), поэтому и разности те же бит в бит.
    Состояние Cantera на входе и на выходе -- X0.
    """
    js = np.arange(p, X0.shape[0], 3)
    h = rel * np.maximum(np.abs(X0[js, c]), floor_c)
    col = X0[:, c].copy()
    col[js] += h
    st.set_comp(c, col)
    Fp = st.eval_residual()
    col[js] -= 2.0 * h
    st.set_comp(c, col)
    Fm = st.eval_residual()
    st.set_comp(c, X0[:, c])
    return h, Fp - Fm


def _assemble_jacobian(N, nv, blocks):
    """J (CSC) из групп (c, p, h, D).

    Шаблон трёхточечный, поэтому изменение невязки в узле i вызвано тем
    возмущённым узлом j = p (mod 3), для которого |i - j| <= 1: D[i] / (2 h_j)
    -- это столбец (j, c) в строках узла i. Нули отбрасываются, как раньше.
    """
    i = np.arange(N)
    comp = np.arange(nv)
    owner = []
    for p in range(3):
        d = (p - i) % 3                      # 0: j = i, 1: j = i + 1, 2: j = i - 1
        j = i + np.where(d == 2, -1, d)
        ok = (j >= 0) & (j < N)
        owner.append((i[ok], j[ok], (j[ok] - p) // 3))
    rows, cols, vals = [], [], []
    for c, p, h, D in blocks:
        ii, jj, slot = owner[p]
        V = D[ii] / (2.0 * h[slot])[:, None]
        nz = V != 0.0
        rows.append((ii[:, None] * nv + comp[None, :])[nz])
        cols.append(np.broadcast_to((jj * nv + c)[:, None], V.shape)[nz])
        vals.append(V[nz])
    n = N * nv
    return sp.csc_matrix((np.concatenate(vals),
                          (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))


def _jac_task(spec, x, mdot, F0, floor, rel, groups):
    """Задание процессу-исполнителю: разности для части групп раскраски."""
    st = _worker_state(spec)
    st.flame.burner.mdot = mdot
    st.set(x)
    if not np.array_equal(st.eval_residual().ravel(), F0):
        raise RuntimeError('невязка в процессе-исполнителе не совпала с невязкой '
                           'главного процесса (пламя построено иначе)')
    X0 = np.asarray(x).reshape(st.npts, st.nv)
    return [_group_diff(st, X0, c, p, floor[c], rel) for c, p in groups]


def jacobian(st, x0, rel=None, spec=None):
    """J = dF/dx центральными разностями с раскраской (шаг rel, по умолчанию JAC_REL).

    spec -- описание пламени (flame_spec) для расчёта групп в процессах;
    используется при st.n >= JAC_PARALLEL_MIN_N и n_workers() > 1.
    Результат не зависит от способа расчёта.
    """
    if rel is None:
        rel = JAC_REL
    nv, N = st.nv, st.npts
    x0 = np.asarray(x0, dtype=float)
    X0 = x0.reshape(N, nv)
    floor = st.scales(x0)
    groups = [(c, p) for c in range(nv) for p in range(3)]
    st.set(x0)
    blocks = None
    if spec is not None and st.n >= JAC_PARALLEL_MIN_N and n_workers() > 1:
        F0 = st.eval_residual().ravel()          # для проверки пламени исполнителей
        W = n_workers()
        chunks = [g for g in (groups[k::W] for k in range(W)) if g]
        out = _pmap('jacobian', _jac_task,
                    [(spec, x0, st.flame.burner.mdot, F0, floor, rel, g) for g in chunks])
        if out is not None:
            blocks = [(c, p) + hd for g, res in zip(chunks, out)
                      for (c, p), hd in zip(g, res)]
    if blocks is None:
        blocks = [(c, p) + _group_diff(st, X0, c, p, floor[c], rel) for c, p in groups]
    return _assemble_jacobian(N, nv, blocks)


def mass_matrix(st, x0, J, kind='physical'):
    """Матрица M при производных по времени: M dx/dt = F(x).

    kind='physical' -- настоящая нестационарная задача:
        * строки T и Y_k во внутренних узлах: 1 (невязки Cantera там уже
          поделены на rho*cp и rho, т.е. имеют вид dT/dt, dY_k/dt);
        * строки неразрывности -- разность потоков rho*u между соседними
          узлами L, R. Физически  rho_L u_L - rho_R u_R = dz * d(rho)/dt,
          d(rho)/dt берётся средним по двум узлам; d(rho)/dT = -rho/T,
          d(rho)/dY_k = -rho*Wbar/W_k (идеальный газ);
        * остальные строки (граничные условия) алгебраические: 0.
      Какие строки являются разностями потоков и с каким знаком/весом,
      определяется по самому якобиану, а не по предположениям о версии.
    kind='cantera' -- вспомогательная матрица Cantera (неразрывность
      мгновенная). Только для сравнения: её собственные числа не физические.
    """
    nv, N = st.nv, st.npts
    X = np.asarray(x0).reshape(N, nv)
    z = st.grid
    iu, iT, isp = st.iu, st.iT, st.isp
    dif = np.concatenate(([iT], isp))
    d = (np.arange(1, N - 1)[:, None] * nv + dif[None, :]).ravel()
    rows, cols, vals = [d], [d], [np.ones(d.size)]
    if kind == 'physical':
        gas, P = st.gas, st.flame.P
        W = gas.molecular_weights
        rho = np.empty(N)
        drho = np.zeros((N, nv))
        for j in range(N):
            gas.TPY = X[j, iT], P, X[j, isp]
            rho[j] = gas.density
            drho[j, iT] = -rho[j] / X[j, iT]
            drho[j, isp] = -rho[j] * gas.mean_molecular_weight / W
        # строки и столбцы velocity: ищем строки ровно с двумя ненулевыми
        # коэффициентами при u в соседних узлах (L < R)
        ru = np.arange(N) * nv + iu
        Ju = J.tocsr()[ru][:, ru]
        Ju.eliminate_zeros()
        Ju.sort_indices()
        jr = np.where(np.diff(Ju.indptr) == 2)[0]
        L = Ju.indices[Ju.indptr[jr]]
        R = Ju.indices[Ju.indptr[jr] + 1]
        adj = (R - L) == 1                         # остальные строки -- алгебраические
        jr, L, R = jr[adj], L[adj], R[adj]
        cL = Ju.data[Ju.indptr[jr]]
        cR = Ju.data[Ju.indptr[jr] + 1]
        w = cL / rho[L]                            # F_r = w * (rho_L u_L - rho_R u_R)
        bad = np.abs(cR / rho[R] + w) > 1e-6 * np.abs(w)
        if bad.any():
            raise RuntimeError('строка %d не похожа на разность потоков'
                               % (jr[bad][0] * nv + iu))
        dz = z[R] - z[L]
        r = jr * nv + iu
        for node in (L, R):
            rows.append(np.repeat(r, dif.size))
            cols.append((node[:, None] * nv + dif[None, :]).ravel())
            vals.append((0.5 * w[:, None] * dz[:, None] * drho[node][:, dif]).ravel())
    elif kind != 'cantera':
        raise ValueError("kind: 'physical' или 'cantera'")
    return sp.csc_matrix((np.concatenate(vals),
                          (np.concatenate(rows), np.concatenate(cols))), shape=(st.n, st.n))


# Доводка с LU якобиана соседнего m (см. polish)
REUSE_MAXIT = 40          # не больше стольких хордовых итераций
REUSE_MAX_DM = 0.1        # LU соседа берётся, только если |m - m_соседа| <= REUSE_MAX_DM*m
REUSE_TIGHT = 1e-3        # доводить до REUSE_TIGHT*tol (а не до tol)
REUSE_PROGRESS = 0.1      # за 3 итерации шаг должен уменьшиться хотя бы в 10 раз, иначе
                          # сходимость медленная (так у CH4 на шагах марша); за одну
                          # итерацию шаг может и вырасти даже со свежим якобианом
REUSE_ACCEPT = 100.0      # шаг < REUSE_ACCEPT*tol, переставший уменьшаться вдвое
REUSE_STALL = 0.5         # (REUSE_STALL), -- уровень округлений: у H2 ~1e-14, у CH4/GRI-3.0
REUSE_FLOOR_IT = 6        # 1e-11...2e-9 (его задают следовые вещества с масштабом ~1e-14,
                          # напр. AR). На нём, как в прежней схеме, ждём шага < tol,
                          # но не дольше REUSE_FLOOR_IT итераций
# Исходы polish (диагностика): reuse -- сошлось с LU соседа, fallback -- пришлось
# вернуться к прежней схеме, fresh -- LU соседа не было (первое вычисление)
POLISH_STATS = {'reuse': 0, 'fallback': 0, 'fresh': 0}


def polish(st, x, maxit=15, tol=1e-10, verbose=False, lu=None, jac=None):
    """Доводка стационара хордовым методом Ньютона.

    Cantera сходится по норме шага с допуском ~1e-4, этого мало: вблизи
    порога Re(lambda) мало, и недосошедшийся стационар даёт шум.

    Прежняя схема (lu=None): якобиан в начальной точке (LU на все итерации)
    и ещё один в итоговой точке для задачи на собственные значения.

    lu -- LU якобиана в близкой точке (соседнее m из марша или Брента).
    Тогда якобиан в начальной точке не считается. Хорда с чужим LU сходится
    линейно со знаменателем ~0.1 (шаг марша 0.04 m_ad) или ~1e-4 (шаги
    Брента), а не ~1e-4, как прежде; поэтому доводка идёт до REUSE_TIGHT*tol,
    и итоговое x совпадает с прежним до округления (~1e-14). Если шаг
    перестал уменьшаться вдвое уже ниже REUSE_ACCEPT*tol, это уровень
    округлений: как и в прежней схеме, ждём шага < tol, но не дольше
    REUSE_FLOOR_IT итераций. Если же за 3 итерации шаг уменьшился меньше чем
    в 1/REUSE_PROGRESS раз или итераций больше REUSE_MAXIT, расчёт
    начинается заново из исходного x по прежней схеме.

    jac -- функция x -> J (по умолчанию jacobian(st, x)).
    Возвращает (x, J), J посчитан в итоговой точке.
    """
    if jac is None:
        def jac(xx):
            return jacobian(st, xx)
    x_in = np.array(x, dtype=float)
    sc_full = np.tile(st.scales(x_in), st.npts)
    if lu is not None:
        x, hist, done, floor_its = x_in, [], False, 0
        for it in range(REUSE_MAXIT):
            try:
                dx = lu.solve(-st.residual(x))
            except Exception:               # хорда ушла в нефизичную область (T < 0 ...)
                break
            x = x + dx
            err = np.max(np.abs(dx) / (np.abs(x) + sc_full))
            if verbose:
                print('    polish (LU соседа) it=%d  max rel step=%.2e' % (it, err))
            if not np.isfinite(err):
                break
            if err < REUSE_TIGHT * tol:
                done = True
                break
            if err < REUSE_ACCEPT * tol:
                if floor_its or (hist and err > REUSE_STALL * hist[-1]):
                    floor_its += 1              # уровень округлений
                    if err < tol or floor_its >= REUSE_FLOOR_IT:
                        done = True
                        break
            elif len(hist) >= 3 and err > REUSE_PROGRESS * hist[-3]:
                break                           # сходимость медленная
            hist.append(err)
        if done:
            if min(hist + [err]) > tol:
                warnings.warn('polish: шаг %.1e > tol (уровень округлений)'
                              % min(hist + [err]))
            POLISH_STATS['reuse'] += 1
            st.set(x)
            return x, jac(x)
        if verbose:
            print('    polish: сходимость с LU соседа медленная, прежняя схема')
    POLISH_STATS['fresh' if lu is None else 'fallback'] += 1
    x = x_in
    lu = spla.splu(jac(x).tocsc())
    for it in range(maxit):
        dx = lu.solve(-st.residual(x))
        x = x + dx
        err = np.max(np.abs(dx) / (np.abs(x) + sc_full))
        if verbose:
            print('    polish it=%d  max rel step=%.2e' % (it, err))
        if err < tol:
            break
    else:
        warnings.warn('polish: шаг %.1e > tol после %d итераций' % (err, maxit))
    st.set(x)
    return x, jac(x)


# ====================================================================
#  Собственные числа
# ====================================================================
# Стартовый вектор ARPACK. Без него ARPACK берёт случайный вектор, и генератор
# продолжается от вызова к вызову: собственные числа зависят от истории
# вызовов в сеансе (у ведущей моды ~1e-8 1/с, у плохо обусловленных
# вещественных до 1e-4). С фиксированным вектором результат воспроизводим.
ARPACK_SEED = 20251105
# Предел перезапусков ARPACK (у SciPy по умолчанию 10*n: при n = 1727 это
# 17 270 перезапусков и ~200 с на одном сдвиге). Сходящиеся случаи укладываются
# в ~50 (H2, 625 узлов, 4000 Гц), так что на них предел не влияет.
EIG_MAXITER = 1000


def _start_vector(n):
    rng = np.random.default_rng(ARPACK_SEED)
    return rng.uniform(-1.0, 1.0, n) + 1j * rng.uniform(-1.0, 1.0, n)


def eig_near(J, M, s, k=8, v0=None):
    """k собственных чисел J v = lambda M v, ближайших к сдвигу s.

    Сдвиг с обращением: у оператора (J - sM)^-1 M собственные числа
    nu = 1/(lambda - s). Алгебраические строки дают nu = 0 (lambda = inf)
    и отбрасываются.
    """
    A = (J - s * M).tocsc().astype(complex)
    lu = spla.splu(A)
    Mc = M.astype(complex)
    op = spla.LinearOperator(J.shape, matvec=lambda v: lu.solve(Mc @ v),
                             dtype=complex)
    if v0 is None:
        v0 = _start_vector(J.shape[0])
    ncv = max(2 * k + 1, 30)
    try:
        nu, V = spla.eigs(op, k=k, which='LM', ncv=ncv, tol=1e-12, v0=v0,
                          maxiter=EIG_MAXITER)
    except spla.ArpackNoConvergence:
        # Медленная сходимость (k-е и следующие числа почти равны по модулю):
        # повтор с подпространством втрое больше; не помогло -- берём сошедшиеся
        try:
            nu, V = spla.eigs(op, k=k, which='LM', ncv=min(J.shape[0] - 1, 3 * ncv),
                              tol=1e-12, v0=v0, maxiter=EIG_MAXITER)
        except spla.ArpackNoConvergence as e:
            nu, V = e.eigenvalues, e.eigenvectors
            if len(nu) == 0:
                raise
            warnings.warn('ARPACK, сдвиг %.4g Гц: сошлись %d из %d собственных чисел'
                          % (np.imag(s) / (2 * np.pi), len(nu), k))
    keep = np.abs(nu) > 1e-14
    return s + 1.0 / nu[keep], V[:, keep]


def _eig_task(J, M, s, k, v0):
    return eig_near(J, M, s, k=k, v0=v0)


def leading_complex(J, M, shifts_hz, k=8, fmin_hz=20.0, parallel=True, extra=()):
    """Самая правая комплексная пара по набору сдвигов i*2*pi*f.

    Сдвиги независимы; при parallel=True они считаются в процессах.
    Возвращает (lambda, v, все найденные собственные числа).
    """
    shifts = [2j * np.pi * fhz for fhz in shifts_hz] + [complex(z) for z in extra]
    v0 = _start_vector(J.shape[0])
    res = None
    if parallel and len(shifts) > 1:
        # высокие частоты считаются дольше -- отдаём их первыми
        order = sorted(range(len(shifts)), key=lambda i: -abs(shifts[i]))
        res = _pmap('shifts', _eig_task, [(J, M, s, k, v0) for s in shifts], order=order)
    if res is None:
        res = [eig_near(J, M, s, k=k, v0=v0) for s in shifts]
    lam_all, vec_all = [], []
    for lam, V in res:
        lam_all.extend(lam)
        vec_all.extend(V.T)
    lam_all = np.array(lam_all)
    cand = np.where(lam_all.imag > 2 * np.pi * fmin_hz)[0]
    if len(cand) == 0:
        raise RuntimeError('комплексных собственных чисел не найдено: '
                           'расширьте набор сдвигов')
    i = cand[np.argmax(lam_all[cand].real)]
    return lam_all[i], vec_all[i], lam_all


def track(J, M, lam_prev, k=6):
    """Собственное число, ближайшее к lam_prev (слежение за модой)."""
    lam, V = eig_near(J, M, lam_prev, k=k)
    i = np.argmin(np.abs(lam - lam_prev))
    return lam[i], V[:, i]


# ====================================================================
#  Подготовка пламени на фиксированной сетке
# ====================================================================
def inlet_gas(mech, phi, fuel, oxidizer, T, P):
    gas = ct.Solution(mech)
    gas.set_equivalence_ratio(phi, fuel, oxidizer)
    gas.TP = T, P
    return gas


def adiabatic_mass_flux(mech, phi, fuel, oxidizer, T, P, width=0.02,
                        refine=(3, 0.06, 0.12)):
    """Адиабатический массовый расход m_ad = rho_u * S_L (FreeFlame)."""
    gas = inlet_gas(mech, phi, fuel, oxidizer, T, P)
    rho_u = gas.density
    ff = ct.FreeFlame(gas, width=width)
    ff.set_refine_criteria(ratio=refine[0], slope=refine[1], curve=refine[2])
    ff.solve(loglevel=0, auto=True)
    return rho_u * ff.velocity[0], ff.velocity[0]


def _burner_flame(mech, phi, fuel, oxidizer, T, P, mdot, width=None, grid=None):
    gas = inlet_gas(mech, phi, fuel, oxidizer, T, P)
    Y_in = gas.Y.copy()
    if grid is not None:
        f = ct.BurnerFlame(gas, grid=grid)
    else:
        f = ct.BurnerFlame(gas, width=width)
    f.P = P
    f.burner.T = T
    f.burner.Y = Y_in
    f.burner.mdot = mdot
    if grid is not None:                 # рецепт для процессов-исполнителей
        _RECIPES.pop(id(f), None)
        _RECIPES[id(f)] = (dict(mech=mech, phi=phi, fuel=fuel, oxidizer=oxidizer,
                                T=T, P=P), np.array(f.grid))
        while len(_RECIPES) > 64:        # хранить только последние
            _RECIPES.pop(next(iter(_RECIPES)))
    return f


def merged_grid(mech, phi, fuel, oxidizer, T, P, mdots, width,
                refine=(2.0, 0.05, 0.08), verbose=True, m_profile=None):
    """Общая сетка: объединение адаптивных сеток Cantera при нескольких m.

    Возвращает (сетка, profile), где profile = (сетка_i, X_i, имена_компонент)
    -- решение для начального приближения: при первом m из mdots или, если
    задан m_profile, при ближайшем к нему (например, к стартовому m марша).
    """
    f = _burner_flame(mech, phi, fuel, oxidizer, T, P, mdots[0], width=width)
    f.set_refine_criteria(ratio=refine[0], slope=refine[1], curve=refine[2])
    grids = []
    profile = None
    best = np.inf
    for i, m in enumerate(mdots):
        f.burner.mdot = m
        f.solve(loglevel=0, auto=(i == 0), refine_grid=True)
        grids.append(np.array(f.grid))
        d = (0.0 if i == 0 else np.inf) if m_profile is None else abs(m - m_profile)
        if d < best:
            best = d
            st = FlameState(f)
            profile = (np.array(f.grid), st.get().reshape(st.npts, st.nv).copy(),
                       list(st.comps))
        if verbose:
            print('  сетка при m = %.4f: %d точек' % (m, len(f.grid)))
    g = np.unique(np.concatenate(grids))
    keep = np.concatenate(([True], np.diff(g) > 1e-12 * width))
    g = g[keep]
    if verbose:
        print('  объединённая сетка: %d точек' % len(g))
    return g, profile


def halve_grid(grid):
    """Вдвое более мелкая сетка (середины интервалов) -- для проверки сходимости."""
    g = np.asarray(grid)
    return np.sort(np.concatenate((g, 0.5 * (g[1:] + g[:-1]))))


def fixed_grid_flame(mech, phi, fuel, oxidizer, T, P, mdot, grid, profile):
    """BurnerFlame на заданной сетке с начальным приближением из profile."""
    f = _burner_flame(mech, phi, fuel, oxidizer, T, P, mdot, grid=grid)
    f.set_initial_guess()
    zg, Xp, comps = profile
    st = FlameState(f)
    X = np.empty((len(grid), st.nv))
    for c, name in enumerate(st.comps):
        X[:, c] = np.interp(grid, zg, Xp[:, comps.index(name)])
    st.set(X.ravel())
    f.solve(loglevel=0, refine_grid=False)
    return f


# ====================================================================
#  Поиск точки Хопфа
# ====================================================================
class HopfResult:
    def __init__(self, **kw):
        self.__dict__.update(kw)

    def __repr__(self):
        return ('HopfResult(m_c=%.6f, f_c=%.2f Hz, m_c/m_ad=%s)'
                % (self.mdot_c, self.f_c,
                   '%.4f' % self.ratio if self.ratio is not None else '-'))


class HopfSearch:
    """Марш по расходу, вилка по знаку Re(lambda), метод Брента.

    flame -- BurnerFlame на фиксированной сетке (сетку не перестраивать).
    parallel -- считать сдвиги глобального поиска (и якобиан больших задач)
        в процессах; число процессов задаёт set_workers().
    reuse_jacobian -- в polish начинать с LU якобиана ближайшего уже
        посчитанного m (False -- прежняя схема с двумя якобианами).
    """

    def __init__(self, flame, shifts_hz=(0, 500, 1000, 1500, 2000, 3000, 4000),
                 kind='physical', verbose=True, fmin_hz=20.0,
                 parallel=True, reuse_jacobian=True):
        # fmin_hz -- моды с частотой ниже этой считаются вещественными.
        # Должна быть заметно ниже ожидаемой f_c (для метана f_c ~ 20 Гц!).
        self.f = flame
        self.fmin_hz = fmin_hz
        self.real_max = []                    # (m, самое правое вещественное lambda)
        self.st = FlameState(flame)
        self.shifts_hz = list(shifts_hz)
        self.kind = kind
        self.verbose = verbose
        self.cache = []                       # (m, x, lambda, v)
        self.parallel = parallel
        self.reuse_jacobian = reuse_jacobian
        self.spec = None
        if parallel:
            try:
                self.spec = flame_spec(flame)
            except Exception:
                self.spec = None
        self._jacs = []                       # (m, J) трёх последних вычислений
        self._lu = (None, None)               # (J, LU) -- чтобы не разлагать J дважды

    def _jac(self, x):
        return jacobian(self.st, x, spec=self.spec)

    def _neighbor_lu(self, m):
        """LU якобиана, посчитанного при ближайшем к m расходе (или None)."""
        if not self.reuse_jacobian or not self._jacs:
            return None
        mJ, J = min(self._jacs, key=lambda e: abs(e[0] - m))
        if abs(mJ - m) > REUSE_MAX_DM * abs(m):
            return None                  # слишком далеко: хорда не сойдётся
        if self._lu[0] is not J:
            self._lu = (J, spla.splu(J.tocsc()))
        return self._lu[1]

    # --- стационар и спектр при данном m ---
    def steady(self, m, x_start=None, m_start=None):
        if x_start is not None:
            self.st.set(x_start)
        self.f.burner.mdot = m
        try:
            self.f.solve(loglevel=0, refine_grid=False)
        except ct.CanteraError as e:
            self._solve_by_steps(m, x_start, m_start, e)
        x, J = polish(self.st, self.st.get(), lu=self._neighbor_lu(m), jac=self._jac)
        self._jacs = (self._jacs + [(m, J)])[-3:]
        M = mass_matrix(self.st, x, J, self.kind)
        return x, J, M

    def _solve_by_steps(self, m, x_start, m_start, err):
        """solve не сошёлся с одного шага: идти к m от m_start шагами (4, затем 16)."""
        if x_start is not None and m_start is not None:
            for n in (4, 16):
                self.st.set(x_start)
                try:
                    for mm in np.linspace(m_start, m, n + 1)[1:]:
                        self.f.burner.mdot = mm
                        self.f.solve(loglevel=0, refine_grid=False)
                    return
                except ct.CanteraError as e:
                    err = e
        raise RuntimeError('m = %.6g: Cantera не нашла стационар (%s)'
                           % (m, ' '.join(str(err).replace('*', '').split())[:200]))

    def _tmax(self, x):
        return np.asarray(x).reshape(self.st.npts, self.st.nv)[:, self.st.iT].max()

    def _nearest(self, m):
        return min(self.cache, key=lambda e: abs(e[0] - m))

    def evaluate(self, m, global_scan=False):
        start = self._nearest(m) if self.cache else None
        x, J, M = self.steady(m, start[1] if start else None, start[0] if start else None)
        if self._tmax(x) < self.f.burner.T + EXTINCT_DT:
            raise RuntimeError('m = %.6g: пламя погасло (T_max = %.0f K), точку Хопфа '
                               'ищите при больших m' % (m, self._tmax(x)))
        if global_scan or start is None:
            # кроме сдвигов shifts_hz -- сдвиг в прежнем собственном числе: мода,
            # ушедшая по частоте в промежуток между сдвигами, не теряется
            lam, v, lam_all = leading_complex(J, M, self.shifts_hz,
                                              fmin_hz=self.fmin_hz,
                                              parallel=self.parallel,
                                              extra=(start[2],) if start else ())
            real = lam_all[np.abs(lam_all.imag) <= 2 * np.pi * self.fmin_hz].real
            if len(real):
                self.real_max.append((m, real.max()))
                if real.max() > 0:
                    warnings.warn('m = %.5g: вещественное (или очень медленное) '
                                  'собственное число %.3g > 0 -- неустойчивость '
                                  'не типа Хопфа или моду отрезал fmin_hz'
                                  % (m, real.max()))
        else:
            lam, v = track(J, M, start[2])
        self.cache.append((m, x, lam, v))
        return lam

    def _check_root(self, m_c, lam_c, evals, fa, fb, xtol):
        """Проверка ответа Брента: корень колебательной моды, а не разрыв.

        Брент ищет смену знака и находит её и там, где Re(lambda) прыгает:
        track следит за собственным числом, ближайшим к прежнему, и при
        широкой вилке может перескочить на другую моду. Такой ответ -- не
        точка Хопфа, и лучше ошибка, чем неверное число в таблице.
        """
        f_c = lam_c.imag / (2 * np.pi)
        if f_c < self.fmin_hz:
            raise RuntimeError(
                'm = %.6g: частота найденной моды %.3g Гц < fmin_hz = %g Гц -- это не '
                'точка Хопфа (слежение перешло на другую, неколебательную моду). '
                'Уменьшите шаг марша dm, чтобы вилка была уже (или fmin_hz, если '
                'такие низкие частоты ожидаются)' % (m_c, f_c, self.fmin_hz))
        win = [r for mm, r in evals if abs(mm - m_c) <= 10 * xtol * abs(m_c)]
        if len(win) >= 2 and max(win) - min(win) > 0.2 * abs(fb - fa):
            raise RuntimeError(
                'm = %.6g: метод Брента сошёлся к разрыву Re(lambda) (рядом значения '
                'от %.3g до %.3g 1/с) -- слежение перескакивает между модами. '
                'Уменьшите шаг марша dm, чтобы вилка была уже' % (m_c, min(win), max(win)))

    # --- основной алгоритм ---
    def find(self, m_start, dm, m_min, xtol=1e-7, m_ad=None, bracket=None,
             deriv_rel=1e-3):
        """Поиск m_c.

        m_start -- расход, при котором стационар устойчив (Re lambda < 0);
        dm      -- шаг марша (знак задаёт направление, обычно dm < 0);
        m_min   -- граница марша; xtol -- относительная точность по m;
        m_ad    -- адиабатический расход (только для печати m_c/m_ad);
        bracket -- (m1, m2): ожидаемая вилка (например, m_c более грубой
                   сетки +- запас). Глобальный поиск на её концах вместо марша
                   от m_start; если устойчив и второй конец, марш продолжается
                   от него, если неустойчив уже первый -- обычный марш от m_start;
        deriv_rel -- шаг центральной разности для d lambda/dm, доля m_c.
                   Шум Re lambda делится на 2*deriv_rel*m_c: у CH4/GRI-3.0 шум
                   ~1e-2 1/с, и при 1e-3 производная шумит на десятки процентов.
        """
        say = print if self.verbose else (lambda *a, **k: None)

        def show(mm, l):
            say('  m = %.5f  Re = %10.3f 1/с   f = %8.2f Гц   Tmax = %4.0f K'
                % (mm, l.real, l.imag / 2 / np.pi, self._tmax(self.cache[-1][1])))

        start = None                          # (m, lambda) устойчивой точки, откуда идти
        pair = None                           # (m устойч., lambda, m неуст., lambda)
        if bracket is not None:
            lo, hi = sorted(bracket)
            first, second = (hi, lo) if dm < 0 else (lo, hi)
            say('  заданная вилка [%.5f, %.5f]' % (lo, hi))
            l1 = self.evaluate(first, global_scan=True)
            show(first, l1)
            if l1.real <= 0:
                l2 = self.evaluate(second, global_scan=True)
                show(second, l2)
                if l2.real > 0:
                    pair = (first, l1, second, l2)
                else:
                    start = (second, l2)
            else:
                say('  первый конец вилки неустойчив: марш от m_start')
        if pair is None:
            if start is None:
                lam = self.evaluate(m_start, global_scan=True)
                show(m_start, lam)
                if lam.real > 0:
                    raise RuntimeError('стартовый режим уже неустойчив: увеличьте m_start')
                start = (m_start, lam)
            m_prev, lam_prev = start
            m = m_prev
            while True:
                m = m + dm
                if (dm < 0 and m < m_min) or (dm > 0 and m > m_min):
                    raise RuntimeError('смена знака не найдена до m = %g' % m_min)
                lam = self.evaluate(m, global_scan=True)
                show(m, lam)
                if lam.real > 0:
                    break
                m_prev, lam_prev = m, lam
            pair = (m_prev, lam_prev, m, lam)

        m_prev, lam_prev, m, lam = pair
        (a, fa), (b, fb) = sorted(((m_prev, lam_prev.real), (m, lam.real)))
        say('  вилка: [%.5f, %.5f], уточнение методом Брента' % (a, b))
        # brentq сначала вычисляет f(a) и f(b); они уже есть (последние точки
        # марша), второй раз стационар и спектр там не считаются
        known = {a: fa, b: fb}
        evals = [(a, fa), (b, fb)]

        def mu(mm):
            if mm in known:
                return known.pop(mm)
            l = self.evaluate(mm)
            evals.append((mm, l.real))
            say('    m = %.7f  Re = %+.4e' % (mm, l.real))
            return l.real

        m_c = brentq(mu, a, b, xtol=xtol * max(abs(a), 1e-12), rtol=1e-12)
        m_c_, x_c, lam_c, v_c = self._nearest(m_c)
        if abs(m_c_ - m_c) > 0:
            lam_c = self.evaluate(m_c)
            _, x_c, lam_c, v_c = self.cache[-1]
        self._check_root(m_c, lam_c, evals, fa, fb, xtol)
        # производная d lambda / dm (центральная разность)
        h = deriv_rel * abs(m_c)
        lp = self.evaluate(m_c + h)
        lm = self.evaluate(m_c - h)
        dlam = (lp - lm) / (2 * h)
        self._jacs, self._lu = [], (None, None)   # больше не нужны (у CH4 это ~100 МБ)
        march = sorted(((e[0], e[2]) for e in self.cache), key=lambda t: t[0])
        return HopfResult(mdot_c=m_c, omega_c=lam_c.imag,
                          f_c=lam_c.imag / (2 * np.pi),
                          period_c=2 * np.pi / lam_c.imag,
                          lam_c=lam_c, dlam_dm=dlam, x_c=x_c, v_c=v_c,
                          grid=self.st.grid, comps=self.st.comps,
                          ratio=(m_c / m_ad if m_ad else None),
                          march=march,
                          real_max=sorted(self.real_max, key=lambda t: t[0]))
