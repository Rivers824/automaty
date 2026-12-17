"""Model zbiornika balastowego i regulatora PI dla zanurzenia łodzi podwodnej."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

# Stałe fizyczne
RHO: float = 1025.0  # gęstość wody morskiej [kg/m^3]
G: float = 9.81      # przyspieszenie ziemskie [m/s^2]

# Zakres sygnału sterującego regulatora PI
U_MIN: float = -10.0  # opróżnianie (odpływ Q_o)
U_MAX: float = 10.0   # napełnianie (dopływ Q_d)


@dataclass(frozen=True)
class Submarine:
    """Parametry łodzi podwodnej i jej zbiornika balastowego."""

    name: str
    length: float      # długość zbiornika [m]
    width: float       # szerokość zbiornika [m]
    h_max: float       # wysokość zbiornika [m]
    Qd_max: float      # maksymalne natężenie dopływu/odpływu [m^3/s]
    V_hull: float      # objętość kadłuba łodzi [m^3]
    S: float           # pole rzutu pionowego (opór wody) [m^2]
    Cd: float          # współczynnik oporu hydrodynamicznego [-]
    default_kp: float  # dobrane wzmocnienie regulatora PI
    default_Ti: float  # dobrany czas zdwojenia regulatora PI [s]

    @property
    def A(self) -> float:
        """Pole powierzchni przekroju poziomego zbiornika [m^2]."""
        return self.length * self.width

    @property
    def Vb_max(self) -> float:
        """Maksymalna pojemność zbiornika balastowego [m^3]."""
        return self.A * self.h_max

    @property
    def m0(self) -> float:
        """Masa bazowa łodzi przy pływalności zerowej [kg]."""
        return RHO * self.V_hull

    @property
    def Fw(self) -> float:
        """Stała siła wyporu Archimedesa przy zanurzeniu [N]."""
        return RHO * G * self.V_hull


SUBMARINES: list[Submarine] = [
    Submarine(
        name="mała łódź podwodna (zbiornik 25 × 3 × 3 m)",
        length=25.0,
        width=3.0,
        h_max=3.0,
        Qd_max=5.0,
        V_hull=1200.0,
        S=400.0,
        Cd=1.1,
        default_kp=0.25,
        default_Ti=40.0,
    ),
    Submarine(
        name="średnia łódź podwodna (zbiornik 50 × 4 × 4 m)",
        length=50.0,
        width=4.0,
        h_max=4.0,
        Qd_max=10.0,
        V_hull=4000.0,
        S=1400.0,
        Cd=1.1,
        default_kp=0.15,
        default_Ti=40.0,
    ),
    Submarine(
        name="duża łódź podwodna (zbiornik 80 × 5 × 4 m)",
        length=80.0,
        width=5.0,
        h_max=4.0,
        Qd_max=15.0,
        V_hull=8000.0,
        S=2800.0,
        Cd=1.1,
        default_kp=0.10,
        default_Ti=50.0,
    ),
]


def required_ballast_volume(sub: Submarine, v_ref: float) -> float:
    """Wyznacza objętość wody balastowej V_b,koncowe potrzebną dla prędkości v*."""
    if v_ref < 0.0:
        raise ValueError("Zadana prędkość zanurzania nie może być ujemna.")
    v_needed = (sub.Cd * sub.S * (v_ref ** 2)) / (2.0 * G)
    return float(min(sub.Vb_max, v_needed))


@dataclass
class SimulationResult:
    """Przebiegi czasowe i wartości końcowe symulacji."""

    t: np.ndarray
    h: np.ndarray
    Vb: np.ndarray
    Vb_ref: np.ndarray
    e: np.ndarray
    u: np.ndarray
    Qd: np.ndarray
    Qo: np.ndarray
    v: np.ndarray
    Fg: np.ndarray
    Fw: np.ndarray
    F_diff: np.ndarray
    Fop: np.ndarray
    Fnet: np.ndarray
    Vb_target: float
    Vb_final: float
    h_final: float
    e_final: float
    overshoot_pct: float
    v_final: float
    iae: float
    submarine: Submarine


def _validate_inputs(
    sub: Submarine,
    v_ref: float,
    kp: float,
    Ti: float,
    h0: float,
    Tp: float,
    Tsim: float,
) -> None:
    if not (0.0 <= v_ref <= 3.0):
        raise ValueError("Prędkość zanurzania v* musi mieścić się w zakresie 0.0 – 3.0 m/s.")
    if not (0.0 <= h0 <= sub.h_max):
        raise ValueError(f"Poziom początkowy h(0) musi mieścić się w zakresie 0.0 – {sub.h_max:.1f} m.")
    if kp <= 0.0:
        raise ValueError("Wzmocnienie kp musi być większe od zera.")
    if Ti <= 0.0:
        raise ValueError("Czas zdwojenia Ti musi być większy od zera.")
    if Tp <= 0.0:
        raise ValueError("Okres próbkowania Tp musi być większy od zera.")
    if Tsim <= Tp:
        raise ValueError("Czas symulacji musi być większy niż okres próbkowania Tp.")


def simulate(
    sub: Submarine,
    v_ref: float,
    kp: float,
    Ti: float,
    h0: float = 0.0,
    Tp: float = 0.5,
    Tsim: float = 180.0,
) -> SimulationResult:
    """Symuluje pętlę regulacji PI zbiornika balastowego i ruch pionowy łodzi."""
    _validate_inputs(sub, v_ref, kp, Ti, h0, Tp, Tsim)

    Vb_target = required_ballast_volume(sub, v_ref)
    N = max(1, int(round(Tsim / Tp)))
    t = np.arange(N + 1, dtype=float) * Tp
    Vb_ref_arr = np.full(N + 1, Vb_target, dtype=float)

    h = np.zeros(N + 1, dtype=float)
    Vb = np.zeros(N + 1, dtype=float)
    e = np.zeros(N + 1, dtype=float)
    u = np.zeros(N + 1, dtype=float)
    Qd = np.zeros(N + 1, dtype=float)
    Qo = np.zeros(N + 1, dtype=float)
    v = np.zeros(N + 1, dtype=float)
    Fg = np.zeros(N + 1, dtype=float)
    Fw = np.full(N + 1, sub.Fw, dtype=float)
    Fop = np.zeros(N + 1, dtype=float)
    Fnet = np.zeros(N + 1, dtype=float)

    h[0] = float(h0)
    v[0] = 0.0
    e_sum = 0.0

    for n in range(N):
        # 1. Urządzenie pomiarowe: przeliczenie zmierzonej wysokości na objętość
        Vb[n] = sub.A * h[n]

        # 2. Węzeł sumacyjny: uchyb regulacji
        e[n] = Vb_target - Vb[n]

        # 3. Regulator PI z nasyceniem [-10, 10] i anti-windup (clamping)
        u_obl = kp * (e[n] + (Tp / Ti) * (e_sum + e[n]))
        u_sat = float(np.clip(u_obl, U_MIN, U_MAX))
        saturates_high = u_obl > U_MAX and e[n] > 0.0
        saturates_low = u_obl < U_MIN and e[n] < 0.0
        if not (saturates_high or saturates_low):
            e_sum += e[n]
        u[n] = u_sat

        # 4. Zawór regulacyjny: przełożenie u na dopływ Q_d lub odpływ Q_o
        if u_sat >= 0.0:
            Qd[n] = (sub.Qd_max / 10.0) * u_sat
            Qo[n] = 0.0
        else:
            Qd[n] = 0.0
            Qo[n] = (sub.Qd_max / 10.0) * (-u_sat)

        # 5. Aktualizacja poziomu wody w zbiorniku (0 <= h <= h_max)
        h_next = h[n] + ((Qd[n] - Qo[n]) / sub.A) * Tp
        h[n + 1] = float(np.clip(h_next, 0.0, sub.h_max))

        # 6. Bilans sił pionowych i prędkość zanurzania łodzi
        m = sub.m0 + RHO * Vb[n]
        Fg[n] = m * G
        Fop[n] = 0.5 * RHO * sub.Cd * sub.S * v[n] * abs(v[n])
        Fnet[n] = Fg[n] - Fw[n] - Fop[n]
        v[n + 1] = max(0.0, v[n] + (Fnet[n] / m) * Tp)

    # Krok końcowy N spójny z h[N] i v[N]
    Vb[N] = sub.A * h[N]
    e[N] = Vb_target - Vb[N]
    u_obl_N = kp * (e[N] + (Tp / Ti) * (e_sum + e[N]))
    u[N] = float(np.clip(u_obl_N, U_MIN, U_MAX))
    if u[N] >= 0.0:
        Qd[N] = (sub.Qd_max / 10.0) * u[N]
        Qo[N] = 0.0
    else:
        Qd[N] = 0.0
        Qo[N] = (sub.Qd_max / 10.0) * (-u[N])
    m_N = sub.m0 + RHO * Vb[N]
    Fg[N] = m_N * G
    Fop[N] = 0.5 * RHO * sub.Cd * sub.S * v[N] * abs(v[N])
    Fnet[N] = Fg[N] - Fw[N] - Fop[N]

    F_diff = Fg - Fw
    e_final = float(e[N])
    iae = float(Tp * np.sum(np.abs(e)))

    if Vb_target > Vb[0] + 1e-6:
        overshoot_pct = max(0.0, (float(np.max(Vb)) - Vb_target) / (Vb_target - float(Vb[0])) * 100.0)
    elif Vb[0] > Vb_target + 1e-6:
        overshoot_pct = max(0.0, (Vb_target - float(np.min(Vb))) / (float(Vb[0]) - Vb_target) * 100.0)
    else:
        overshoot_pct = 0.0

    return SimulationResult(
        t=t,
        h=h,
        Vb=Vb,
        Vb_ref=Vb_ref_arr,
        e=e,
        u=u,
        Qd=Qd,
        Qo=Qo,
        v=v,
        Fg=Fg,
        Fw=Fw,
        F_diff=F_diff,
        Fop=Fop,
        Fnet=Fnet,
        Vb_target=Vb_target,
        Vb_final=float(Vb[N]),
        h_final=float(h[N]),
        e_final=e_final,
        overshoot_pct=float(overshoot_pct),
        v_final=float(v[N]),
        iae=iae,
        submarine=sub,
    )
