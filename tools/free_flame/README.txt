Сравнение двух вариантов рекомбинации в свободном пламени
========================================================

Условия: 298 K, 101325 Па, H2/воздух, N2/O2 = 3,76 по молям, mixture-averaged, без Соре.
Номера R относятся к отдельным направлениям в mech.pdf. Константы из Warnatz.yaml.
Во всех трёх QSS-вариантах одинаковые балансы:
O:   R1 - R2 - R3 + R4 + R7 - R8 + R21 - R23 = 0
OH:  R1 - R2 + R3 - R4 - R5 + R6 - 2R7 + 2R8 + 2R17 + R23 - R25 = 0
HO2: R15 - R17 - R19 - R21 - R23 - R25 = 0
Omega1 = R1 - R2 + R17 + R21
both23:       Omega2 = R9 - R10 + R11 - R12 + R15 - R16
both23_no10:  Omega2 = R9       + R11 - R12 + R15 - R16
forwardII:    Omega2 = R9       + R11       + R15
Транспортная модель включает отдельное уравнение H2O. QSS-радикалы входят в химию, свойства переносимой смеси вычисляются по H2, O2, H, H2O, N2.

Рисунки в directional
stageII_flame.png — фронт и горячий хвост для T, q и H.
stageII_species.png — профили всех семи реагирующих компонентов редуцированной схемы.
Ноль на оси соответствует изотерме 1000 K. Кривые построены по файлам tail250_*.
stageII_stations.csv — T в K, heat в Вт/м³, концентрации в кмоль/м³ на одинаковых расстояниях.
stageII_metrics.csv — расхождения двух QSS-вариантов в окне от −0,25 до +0,5 мм и значения у выхода.
mesh_500.csv, mesh_250.csv — результаты на удвоенной по всему фронту сетке с ограничением максимального шага 0,50 и 0,25 мм.
Полная длина расчётной области 80 мм. Выходная температура относится к конечной длине.
stageII_verify.csv — относительные невязки QSS и стадий при независимом пересчёте элементарных скоростей в узлах.
Массивы NPZ: x [м], u [м/с], T [K], heat [Вт/м³], Y [кг/кг, порядок names], Cfast [кмоль/м³, порядок O, OH, HO2], stages [кмоль/(м³·с), I, II].
Опорные профили full_* в корне использованы для инициализации.

Воспроизведение в Python 3.12 с Cantera 3.2, NumPy, Numba, Matplotlib и pandas:
python directional_model.py directional/both23.json
python directional_model.py directional/both23_no10.json
python directional_model.py directional/forwardII.json
python stageII_mesh.py
python stageII_reference.py
python stageII_profiles.py
