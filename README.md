# Regulacja zanurzenia łodzi podwodnej — regulator PI

Aplikacja okienkowa w języku Python (`Tkinter` + `Matplotlib` + `NumPy` + `Pillow`) dla kursu „Podstawy automatyki”, wyposażona w tryb ciemny/jasny oraz interaktywną wizualizację 3D zanurzania (`przejdź do symulacji`).

## Uruchomienie

```bash
python main.py
```

Uruchomienie testów jednostkowych:

```bash
python -m unittest test_model.py -v
```

## Struktura projektu

- `main.py` — punkt startowy aplikacji.
- `model.py` — model zbiornika balastowego, bilans sił łodzi podwodnej oraz dyskretny regulator PI.
- `app.py` — główne okno aplikacji z trybem ciemnym/jasnym, suwakami parametrów, kartami KPI oraz 3 wykresami przebiegów.
- `sim3d.py` — inżynierska wizualizacja 3D procesu napełniania balastów i zanurzania łodzi (z kamerą 3D, wskazaniem głębokości, prędkości oraz poziomu wody w balastach).
- `test_model.py` — testy jednostkowe modelu, etykiet wykresów oraz renderera 3D.

## Model matematyczny obiektu i pętli regulacji

Dla domyślnego zbiornika balastowego o wymiarach $50\text{ m} \times 4\text{ m} \times 4\text{ m}$ ($A = 200\text{ m}^2$, $h_{\max} = 4\text{ m}$, $V_{b,\max} = 800\text{ m}^3$) obowiązują zależności:

1. **Równanie różniczkowe obiektu (zbiornika) z dopływem i odpływem:**
   $$\frac{dh(t)}{dt} = \frac{1}{A}\bigl(Q_d(t) - Q_o(t)\bigr)$$
2. **Postać różnicowa i rekurencyjna ($T_p$ – okres próbkowania):**
   $$\frac{\Delta h(n)}{T_p} = \frac{1}{A}\bigl(Q_d(n) - Q_o(n)\bigr) \implies h(n+1) = \frac{1}{A}\bigl(Q_d(n) - Q_o(n)\bigr)T_p + h(n), \quad 0 \le h(n+1) \le h_{\max}$$
3. **Urządzenie pomiarowe (przeliczenie wysokości na objętość):**
   $$V_b(n) = A \cdot h(n)$$
4. **Wartość zadana objętości wody dla żądanej prędkości zanurzania $v^*$:**
   $$V_{b,\text{koncowe}} = \min\!\left(V_{b,\max},\; \frac{C_d \cdot S \cdot (v^*)^2}{2g}\right)$$
5. **Węzeł sumacyjny i regulator PI:**
   $$e(n) = V_{b,\text{koncowe}} - V_b(n), \qquad u_{\text{obl}}(n) = k_p \left( e(n) + \frac{T_p}{T_i}\sum_{i=0}^{n} e(i) \right)$$
   $$u(n) = \min\bigl(\max(u_{\text{obl}}(n),\, -10),\, 10\bigr)$$
6. **Zawór regulacyjny:**
   - dla $u(n) \ge 0$ (napełnianie): $Q_d(n) = \frac{Q_{d,\max}}{10}\,u(n)$, $Q_o(n) = 0$
   - dla $u(n) < 0$ (opróżnianie): $Q_d(n) = 0$, $Q_o(n) = \frac{Q_{d,\max}}{10}\,(-u(n))$
7. **Bilans sił pionowych łodzi podwodnej:**
   $$m(n) = \rho V + \rho V_b(n), \qquad m(n)\frac{dv(t)}{dt} = m(n)g - \rho g V - \frac{1}{2}\rho C_d S v(t)|v(t)|$$
