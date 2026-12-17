"""Estetyczna studencka aplikacja okienkowa z trybem ciemnym/jasnym i symulacją 3D."""

from __future__ import annotations

import tkinter as tk
from tkinter import messagebox, ttk

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from model import (
    SUBMARINES,
    SimulationResult,
    Submarine,
    required_ballast_volume,
    simulate,
)
from sim3d import Submarine3DWindow

DARK_THEME: dict[str, str] = {
    "bg_app": "#0b1120",
    "bg_card": "#131c2e",
    "border_card": "#1f2d45",
    "text_main": "#f1f5f9",
    "text_muted": "#94a3b8",
    "entry_bg": "#0f172a",
    "entry_border": "#334155",
    "trough": "#1e293b",
    "slider_active": "#38bdf8",
    "badge_bg": "#0f2744",
    "badge_fg": "#38bdf8",
    "btn_primary": "#2563eb",
    "btn_primary_hover": "#1d4ed8",
    "btn_3d": "#0891b2",
    "btn_3d_hover": "#0e7490",
    "btn_toggle_bg": "#1e293b",
    "btn_toggle_fg": "#e2e8f0",
    "grid": "#1f2d45",
    "spine": "#334155",
    "tick": "#94a3b8",
    "plot_text": "#e2e8f0",
    "ref_line": "#94a3b8",
}

LIGHT_THEME: dict[str, str] = {
    "bg_app": "#f4f6f9",
    "bg_card": "#ffffff",
    "border_card": "#dfe3e8",
    "text_main": "#1f2937",
    "text_muted": "#6b7280",
    "entry_bg": "#ffffff",
    "entry_border": "#cbd5e1",
    "trough": "#e5e7eb",
    "slider_active": "#635bff",
    "badge_bg": "#eef4ff",
    "badge_fg": "#1e40af",
    "btn_primary": "#1a73e8",
    "btn_primary_hover": "#1557b0",
    "btn_3d": "#0891b2",
    "btn_3d_hover": "#0e7490",
    "btn_toggle_bg": "#e2e8f0",
    "btn_toggle_fg": "#1e293b",
    "grid": "#e5e7eb",
    "spine": "#d1d5db",
    "tick": "#4b5563",
    "plot_text": "#1f2937",
    "ref_line": "#374151",
}

KPI_ACCENTS = ("#38bdf8", "#34d399", "#f59e0b", "#a78bfa", "#60a5fa")


def plot_results(
    figure: Figure, result: SimulationResult, dark_mode: bool = True
) -> None:
    """Rysuje 3 wykresy ułożone pionowo (opisy wyłącznie małymi literami, bez 'vs')."""
    theme = DARK_THEME if dark_mode else LIGHT_THEME
    figure.clear()
    figure.patch.set_facecolor(theme["bg_card"])
    axes = figure.subplots(3, 1, sharex=False)
    t = result.t

    for ax in axes:
        ax.set_facecolor(theme["bg_card"])
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color(theme["spine"])
        ax.spines["bottom"].set_color(theme["spine"])
        ax.grid(True, color=theme["grid"], linestyle="-", linewidth=0.8)
        ax.tick_params(colors=theme["tick"], labelsize=8)

    # a) Objętość wody w zbiorniku balastowym
    ax_a = axes[0]
    col_vb = "#38bdf8" if dark_mode else "#1f77b4"
    ax_a.plot(
        t,
        result.Vb_ref,
        color=theme["ref_line"],
        linestyle="--",
        linewidth=1.5,
        label="objętość zadana",
    )
    ax_a.plot(
        t,
        result.Vb,
        color=col_vb,
        linewidth=2.1,
        label="objętość w zbiorniku",
    )
    ax_a.fill_between(t, 0.0, result.Vb, color=col_vb, alpha=0.10)
    ax_a.set_title(
        "a) objętość wody w zbiorniku balastowym dąży do wartości zadanej",
        loc="left",
        fontsize=10,
        color=theme["plot_text"],
        pad=22,
    )
    ax_a.set_xlabel("czas [s]", fontsize=9, color=theme["plot_text"])
    ax_a.set_ylabel("objętość wody [m³]", fontsize=9, color=theme["plot_text"])
    leg_a = ax_a.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=2,
        frameon=False,
        fontsize=8,
    )
    for txt in leg_a.get_texts():
        txt.set_color(theme["plot_text"])

    # b) Bilans sił pionowych
    ax_b = axes[1]
    ax_b.plot(
        t,
        result.F_diff / 1000.0,
        color="#fbbf24" if dark_mode else "#f59e0b",
        linewidth=1.9,
        label="nadwyżka ciężaru nad wyporem",
    )
    ax_b.plot(
        t,
        result.Fop / 1000.0,
        color="#34d399" if dark_mode else "#10b981",
        linewidth=1.7,
        linestyle="-.",
        label="siła oporu wody",
    )
    ax_b.plot(
        t,
        result.Fnet / 1000.0,
        color="#a78bfa" if dark_mode else "#6366f1",
        linewidth=1.9,
        label="siła wypadkowa",
    )
    ax_b.axhline(0.0, color=theme["spine"], linewidth=0.9)
    ax_b.set_title(
        "b) bilans sił pionowych: nadwyżka ciężaru i opór wody",
        loc="left",
        fontsize=10,
        color=theme["plot_text"],
        pad=22,
    )
    ax_b.set_xlabel("czas [s]", fontsize=9, color=theme["plot_text"])
    ax_b.set_ylabel("siła [kN]", fontsize=9, color=theme["plot_text"])
    leg_b = ax_b.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=3,
        frameon=False,
        fontsize=8,
    )
    for txt in leg_b.get_texts():
        txt.set_color(theme["plot_text"])

    # c) Sygnał sterujący regulatora
    ax_c = axes[2]
    col_u = "#60a5fa" if dark_mode else "#1a73e8"
    ax_c.axhline(0.0, color=theme["spine"], linestyle="--", linewidth=0.9)
    ax_c.plot(
        t,
        result.u,
        color=col_u,
        linewidth=2.1,
        label="sygnał sterujący u(t)",
    )
    ax_c.fill_between(t, 0.0, result.u, color=col_u, alpha=0.10)
    ax_c.set_title(
        "c) sygnał sterujący regulatora",
        loc="left",
        fontsize=10,
        color=theme["plot_text"],
        pad=22,
    )
    ax_c.set_xlabel("czas [s]", fontsize=9, color=theme["plot_text"])
    ax_c.set_ylabel("sygnał sterujący [-]", fontsize=9, color=theme["plot_text"])
    ax_c.set_ylim(-11.2, 11.2)
    leg_c = ax_c.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=1,
        frameon=False,
        fontsize=8,
    )
    for txt in leg_c.get_texts():
        txt.set_color(theme["plot_text"])

    ax_c.text(
        0.01,
        0.72,
        "u > 0: dopływ wody (napełnianie)",
        transform=ax_c.transAxes,
        fontsize=8,
        color="#f87171" if dark_mode else "#dc2626",
    )
    ax_c.text(
        0.01,
        0.08,
        "u < 0: odpływ wody (opróżnianie)",
        transform=ax_c.transAxes,
        fontsize=8,
        color="#38bdf8" if dark_mode else "#2563eb",
    )

    figure.subplots_adjust(left=0.09, right=0.97, top=0.93, bottom=0.07, hspace=0.58)


def _parse_float(text: str, field_name: str) -> float:
    """Konwertuje napis z pola tekstowego na liczbę float (kropka lub przecinek)."""
    cleaned = text.strip().replace(",", ".")
    if not cleaned:
        raise ValueError(f"Pole '{field_name}' nie może być puste.")
    try:
        return float(cleaned)
    except ValueError as exc:
        raise ValueError(f"Nieprawidłowa wartość w polu '{field_name}': {text}") from exc


class SubmarineApp(tk.Tk):
    """Nowoczesna studencka aplikacja okienkowa z ciemnym trybem i podglądem 3D."""

    def __init__(self) -> None:
        super().__init__()
        self.title("Regulacja zanurzenia łodzi podwodnej — regulator PI")
        self.geometry("1300x850")
        self.minsize(1080, 700)

        self.dark_mode: bool = True
        self._style = ttk.Style(self)
        if "clam" in self._style.theme_names():
            self._style.theme_use("clam")

        self._sub_map: dict[str, Submarine] = {s.name: s for s in SUBMARINES}
        self._current_sub: Submarine = SUBMARINES[1]
        self._last_result: SimulationResult | None = None
        self._win_3d: Submarine3DWindow | None = None
        self._syncing = False

        # Rejestr widżetów do szybkiego przełączania motywu
        self._bg_frames: list[tk.Widget] = []
        self._card_frames: list[tk.Frame] = []
        self._main_labels: list[tk.Label] = []
        self._muted_labels: list[tk.Label] = []
        self._sliders: list[tk.Scale] = []
        self._entries: list[tk.Entry] = []

        self._init_vars()
        self._build_ui()
        self._apply_theme()
        self._on_submarine_changed(run_now=False)
        self.execute_simulation()

    def _init_vars(self) -> None:
        self.var_sub_name = tk.StringVar(value=self._current_sub.name)
        self.var_sub_info = tk.StringVar()

        self.var_v_ref = tk.DoubleVar(value=2.0)
        self.var_v_ref_text = tk.StringVar(value="2.0")
        self.var_needed_water = tk.StringVar()

        self.var_h0 = tk.DoubleVar(value=0.0)
        self.var_h0_text = tk.StringVar(value="0.0")

        self.var_kp = tk.DoubleVar(value=self._current_sub.default_kp)
        self.var_kp_text = tk.StringVar(value=f"{self._current_sub.default_kp:.2f}")

        self.var_ti = tk.DoubleVar(value=self._current_sub.default_Ti)
        self.var_ti_text = tk.StringVar(value=f"{self._current_sub.default_Ti:.0f}")

        self.var_tsim = tk.DoubleVar(value=180.0)
        self.var_tsim_text = tk.StringVar(value="180")

        self.var_tp = tk.DoubleVar(value=0.5)
        self.var_tp_text = tk.StringVar(value="0.5")

        self.kpi_vars: dict[str, tk.StringVar] = {
            "target": tk.StringVar(value="-"),
            "final": tk.StringVar(value="-"),
            "error": tk.StringVar(value="-"),
            "overshoot": tk.StringVar(value="-"),
            "velocity": tk.StringVar(value="-"),
        }

    def _make_card(self, parent: tk.Widget, title: str | None = None) -> tk.Frame:
        card = tk.Frame(parent, highlightthickness=1, padx=12, pady=10)
        self._card_frames.append(card)
        if title:
            lbl = tk.Label(card, text=title, font=("Segoe UI", 10, "bold"), anchor="w")
            lbl.pack(fill="x", pady=(0, 6))
            self._main_labels.append(lbl)
        return card

    def _build_ui(self) -> None:
        header = tk.Frame(self, padx=16, pady=10)
        header.pack(fill="x")
        self._bg_frames.append(header)
        header.columnconfigure(0, weight=1)

        title_box = tk.Frame(header)
        title_box.grid(row=0, column=0, sticky="ew")
        self._bg_frames.append(title_box)

        lbl_title = tk.Label(
            title_box,
            text="regulacja zanurzenia łodzi podwodnej",
            font=("Segoe UI", 16, "bold"),
            anchor="w",
        )
        lbl_title.pack(fill="x")
        self._main_labels.append(lbl_title)

        lbl_sub = tk.Label(
            title_box,
            text=(
                "Regulator PI steruje dopływem (u > 0) i odpływem (u < 0) wody w zbiorniku balastowym, "
                "aby osiągnąć objętość potrzebną do zadanej prędkości zanurzania."
            ),
            font=("Segoe UI", 9),
            anchor="w",
        )
        lbl_sub.pack(fill="x", pady=(2, 0))
        self._muted_labels.append(lbl_sub)

        self.btn_theme = tk.Button(
            header,
            text="tryb jasny",
            relief="flat",
            font=("Segoe UI", 9, "bold"),
            padx=12,
            pady=5,
            cursor="hand2",
            command=self.toggle_theme,
        )
        self.btn_theme.grid(row=0, column=1, sticky="e", padx=(12, 0))

        body = tk.Frame(self, padx=16, pady=4)
        body.pack(fill="both", expand=True)
        self._bg_frames.append(body)
        body.columnconfigure(0, weight=0)
        body.columnconfigure(1, weight=1)
        body.rowconfigure(0, weight=1)

        self._build_left_panel(body)
        self._build_right_panel(body)

    def _build_left_panel(self, parent: tk.Widget) -> None:
        left_wrap = tk.Frame(parent, width=350)
        left_wrap.grid(row=0, column=0, sticky="nsew", padx=(0, 12), pady=(0, 12))
        left_wrap.grid_propagate(False)
        left_wrap.rowconfigure(0, weight=1)
        left_wrap.columnconfigure(0, weight=1)
        self._bg_frames.append(left_wrap)

        self.left_canvas = tk.Canvas(left_wrap, highlightthickness=0, borderwidth=0)
        scroll = ttk.Scrollbar(left_wrap, orient="vertical", command=self.left_canvas.yview)
        self.left_canvas.configure(yscrollcommand=scroll.set)
        self.left_canvas.grid(row=0, column=0, sticky="nsew")
        scroll.grid(row=0, column=1, sticky="ns")

        panel = tk.Frame(self.left_canvas)
        self._bg_frames.append(panel)
        win_id = self.left_canvas.create_window((0, 0), window=panel, anchor="nw")

        panel.bind(
            "<Configure>", lambda _e: self.left_canvas.configure(scrollregion=self.left_canvas.bbox("all"))
        )
        self.left_canvas.bind("<Configure>", lambda e: self.left_canvas.itemconfigure(win_id, width=e.width))
        self.left_canvas.bind(
            "<Enter>",
            lambda _e: self.left_canvas.bind_all(
                "<MouseWheel>", lambda ev: self.left_canvas.yview_scroll(int(-ev.delta / 120), "units")
            ),
        )
        self.left_canvas.bind("<Leave>", lambda _e: self.left_canvas.unbind_all("<MouseWheel>"))

        # Karta 1: obiekt
        card_obj = self._make_card(panel, "obiekt")
        card_obj.pack(fill="x", pady=(0, 8))
        self.combo_sub = ttk.Combobox(
            card_obj,
            textvariable=self.var_sub_name,
            values=list(self._sub_map.keys()),
            state="readonly",
            font=("Segoe UI", 9),
        )
        self.combo_sub.pack(fill="x", pady=(0, 6))
        self.combo_sub.bind(
            "<<ComboboxSelected>>", lambda _e: self._on_submarine_changed(run_now=False)
        )
        lbl_info = tk.Label(
            card_obj,
            textvariable=self.var_sub_info,
            font=("Segoe UI", 8),
            justify="left",
            anchor="w",
        )
        lbl_info.pack(fill="x")
        self._muted_labels.append(lbl_info)

        # Karta 2: cel regulacji
        card_goal = self._make_card(panel, "cel regulacji")
        card_goal.pack(fill="x", pady=(0, 8))
        self.scale_v_ref, self.entry_v_ref = self._add_slider_with_entry(
            card_goal,
            "prędkość zanurzania v* [m/s]",
            self.var_v_ref,
            self.var_v_ref_text,
            0.2,
            3.0,
            0.1,
            "{:.1f}",
            on_change=self._update_needed_water_label,
        )
        self.lbl_needed_water = tk.Label(
            card_goal,
            textvariable=self.var_needed_water,
            font=("Segoe UI", 8, "bold"),
            padx=8,
            pady=4,
            anchor="w",
        )
        self.lbl_needed_water.pack(fill="x", pady=(0, 6))

        self.scale_h0, self.entry_h0 = self._add_slider_with_entry(
            card_goal,
            "poziom początkowy h(0) [m]",
            self.var_h0,
            self.var_h0_text,
            0.0,
            4.0,
            0.1,
            "{:.1f}",
        )

        # Karta 3: regulator PI
        card_pi = self._make_card(panel, "regulator PI")
        card_pi.pack(fill="x", pady=(0, 8))
        self.scale_kp, self.entry_kp = self._add_slider_with_entry(
            card_pi,
            "wzmocnienie kp",
            self.var_kp,
            self.var_kp_text,
            0.01,
            0.50,
            0.01,
            "{:.2f}",
        )
        self.scale_ti, self.entry_ti = self._add_slider_with_entry(
            card_pi,
            "czas zdwojenia Ti [s]",
            self.var_ti,
            self.var_ti_text,
            5.0,
            100.0,
            1.0,
            "{:.0f}",
        )
        lbl_pi_note = tk.Label(
            card_pi,
            text="Po wybraniu łodzi suwaki ustawiają się na dobrane nastawy.",
            font=("Segoe UI", 8),
            anchor="w",
            wraplength=295,
            justify="left",
        )
        lbl_pi_note.pack(fill="x", pady=(2, 0))
        self._muted_labels.append(lbl_pi_note)

        # Karta 4: symulacja
        card_sim = self._make_card(panel, "symulacja")
        card_sim.pack(fill="x", pady=(0, 10))
        self.scale_tsim, self.entry_tsim = self._add_slider_with_entry(
            card_sim,
            "czas symulacji [s]",
            self.var_tsim,
            self.var_tsim_text,
            30.0,
            300.0,
            10.0,
            "{:.0f}",
        )
        self.scale_tp, self.entry_tp = self._add_slider_with_entry(
            card_sim,
            "okres próbkowania Tp [s]",
            self.var_tp,
            self.var_tp_text,
            0.1,
            2.0,
            0.1,
            "{:.1f}",
        )

        # Przyciski główne
        self.btn_run = tk.Button(
            panel,
            text="wykonaj obliczenia",
            fg="#ffffff",
            activeforeground="#ffffff",
            relief="flat",
            font=("Segoe UI", 10, "bold"),
            cursor="hand2",
            pady=9,
            command=self.execute_simulation,
        )
        self.btn_run.pack(fill="x", pady=(0, 8))

        self.btn_3d = tk.Button(
            panel,
            text="przejdź do symulacji",
            fg="#ffffff",
            activeforeground="#ffffff",
            relief="flat",
            font=("Segoe UI", 10, "bold"),
            cursor="hand2",
            pady=9,
            command=self.open_3d_simulation,
        )
        self.btn_3d.pack(fill="x", pady=(0, 4))

    def _add_slider_with_entry(
        self,
        parent: tk.Widget,
        label: str,
        var_num: tk.DoubleVar,
        var_text: tk.StringVar,
        from_: float,
        to: float,
        resolution: float,
        fmt: str,
        on_change: callable | None = None,
    ) -> tuple[tk.Scale, tk.Entry]:
        block = tk.Frame(parent)
        block.pack(fill="x", pady=(0, 4))
        self._card_frames.append(block)

        lbl = tk.Label(block, text=label, font=("Segoe UI", 9), anchor="w")
        lbl.pack(fill="x")
        self._main_labels.append(lbl)

        row = tk.Frame(block)
        row.pack(fill="x")
        row.columnconfigure(0, weight=1)
        self._card_frames.append(row)

        scale = tk.Scale(
            row,
            variable=var_num,
            from_=from_,
            to=to,
            resolution=resolution,
            orient="horizontal",
            showvalue=False,
            highlightthickness=0,
            bd=0,
            sliderrelief="flat",
        )
        scale.grid(row=0, column=0, sticky="ew", padx=(0, 8))
        self._sliders.append(scale)

        entry = tk.Entry(
            row,
            textvariable=var_text,
            width=7,
            justify="center",
            relief="solid",
            bd=1,
            highlightthickness=0,
            font=("Segoe UI", 9),
        )
        entry.grid(row=0, column=1, sticky="e")
        self._entries.append(entry)

        def _from_scale(_val: str) -> None:
            if self._syncing:
                return
            self._syncing = True
            var_text.set(fmt.format(var_num.get()))
            self._syncing = False
            if on_change is not None:
                on_change()

        def _from_entry(_event: tk.Event | None = None) -> None:
            if self._syncing:
                return
            try:
                val = _parse_float(var_text.get(), label)
            except ValueError:
                return
            c_min = float(scale.cget("from"))
            c_max = float(scale.cget("to"))
            val_clamped = max(c_min, min(c_max, val))
            self._syncing = True
            var_num.set(val_clamped)
            self._syncing = False
            if on_change is not None:
                on_change()

        scale.configure(command=_from_scale)
        entry.bind("<FocusOut>", _from_entry)
        entry.bind("<Return>", _from_entry)
        return scale, entry

    def _build_right_panel(self, parent: tk.Widget) -> None:
        right = tk.Frame(parent)
        right.grid(row=0, column=1, sticky="nsew", pady=(0, 12))
        right.rowconfigure(1, weight=1)
        right.columnconfigure(0, weight=1)
        self._bg_frames.append(right)

        kpi_row = tk.Frame(right)
        kpi_row.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        self._bg_frames.append(kpi_row)

        kpi_specs = [
            ("cel: woda V_b*", "target"),
            ("osiągnięta woda V_b", "final"),
            ("uchyb na końcu", "error"),
            ("przeregulowanie", "overshoot"),
            ("prędkość zanurzania", "velocity"),
        ]
        for idx, (title, key) in enumerate(kpi_specs):
            kpi_row.columnconfigure(idx, weight=1)
            card = tk.Frame(kpi_row, highlightthickness=1, padx=0, pady=0)
            padx = (0, 6) if idx < len(kpi_specs) - 1 else (0, 0)
            card.grid(row=0, column=idx, sticky="ew", padx=padx)
            self._card_frames.append(card)

            # Cienki kolorowy pasek akcentowy nad kartą KPI
            tk.Frame(card, bg=KPI_ACCENTS[idx], height=3).pack(fill="x")

            inner = tk.Frame(card, padx=10, pady=8)
            inner.pack(fill="both", expand=True)
            self._card_frames.append(inner)

            lbl_k = tk.Label(inner, text=title, font=("Segoe UI", 8), anchor="w")
            lbl_k.pack(fill="x")
            self._muted_labels.append(lbl_k)

            lbl_v = tk.Label(
                inner, textvariable=self.kpi_vars[key], font=("Segoe UI", 13, "bold"), anchor="w"
            )
            lbl_v.pack(fill="x", pady=(2, 0))
            self._main_labels.append(lbl_v)

        plot_card = self._make_card(right)
        plot_card.grid(row=1, column=0, sticky="nsew")
        plot_card.rowconfigure(0, weight=1)
        plot_card.columnconfigure(0, weight=1)

        self.figure = Figure(figsize=(8.6, 6.8), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.figure, master=plot_card)
        self.canvas.get_tk_widget().grid(row=0, column=0, sticky="nsew")

    def _apply_theme(self) -> None:
        theme = DARK_THEME if self.dark_mode else LIGHT_THEME
        self.configure(bg=theme["bg_app"])
        self.left_canvas.configure(bg=theme["bg_app"])
        self.canvas.get_tk_widget().configure(bg=theme["bg_card"])

        for w in self._bg_frames:
            w.configure(bg=theme["bg_app"])
        for c in self._card_frames:
            c.configure(bg=theme["bg_card"])
            if "highlightbackground" in c.keys() and c.cget("highlightthickness") > 0:
                c.configure(highlightbackground=theme["border_card"])
        for lbl in self._main_labels:
            lbl.configure(bg=theme["bg_card"], fg=theme["text_main"])
        for lbl in self._muted_labels:
            bg = theme["bg_app"] if lbl.master in self._bg_frames else theme["bg_card"]
            lbl.configure(bg=bg, fg=theme["text_muted"])

        # Tytuł aplikacji w nagłówku leży na bg_app
        self._main_labels[0].configure(bg=theme["bg_app"], fg=theme["text_main"])

        for sc in self._sliders:
            sc.configure(
                bg=theme["bg_card"],
                troughcolor=theme["trough"],
                activebackground=theme["slider_active"],
            )
        for ent in self._entries:
            ent.configure(
                bg=theme["entry_bg"],
                fg=theme["text_main"],
                insertbackground=theme["text_main"],
                highlightbackground=theme["entry_border"],
            )

        self.lbl_needed_water.configure(bg=theme["badge_bg"], fg=theme["badge_fg"])
        self.btn_run.configure(
            bg=theme["btn_primary"], activebackground=theme["btn_primary_hover"]
        )
        self.btn_3d.configure(
            bg=theme["btn_3d"], activebackground=theme["btn_3d_hover"]
        )
        self.btn_theme.configure(
            bg=theme["btn_toggle_bg"],
            fg=theme["btn_toggle_fg"],
            text="tryb jasny" if self.dark_mode else "tryb ciemny",
        )

        self._style.configure(
            "TCombobox",
            fieldbackground=theme["entry_bg"],
            background=theme["bg_card"],
            foreground=theme["text_main"],
            padding=4,
        )
        self._style.map(
            "TCombobox",
            fieldbackground=[("readonly", theme["entry_bg"])],
            foreground=[("readonly", theme["text_main"])],
            selectbackground=[("readonly", theme["entry_bg"])],
            selectforeground=[("readonly", theme["text_main"])],
        )

        if self._last_result is not None:
            plot_results(self.figure, self._last_result, dark_mode=self.dark_mode)
            self.canvas.draw()

    def toggle_theme(self) -> None:
        """Przełącza motyw aplikacji między trybem ciemnym i jasnym."""
        self.dark_mode = not self.dark_mode
        self._apply_theme()

    def _on_submarine_changed(self, run_now: bool = False) -> None:
        sub = self._sub_map[self.var_sub_name.get()]
        self._current_sub = sub

        self.var_sub_info.set(
            f"zbiornik {sub.length:.0f}×{sub.width:.0f}×{sub.h_max:.0f} m "
            f"(A = {sub.A:.0f} m², V_b,max = {sub.Vb_max:.0f} m³)\n"
            f"Q_max = {sub.Qd_max:.0f} m³/s | objętość łodzi V = {sub.V_hull:.0f} m³"
        )

        self.scale_h0.configure(to=sub.h_max)
        h0_clamped = min(max(self.var_h0.get(), 0.0), sub.h_max)

        self._syncing = True
        self.var_h0.set(h0_clamped)
        self.var_h0_text.set(f"{h0_clamped:.1f}")
        self.var_kp.set(sub.default_kp)
        self.var_kp_text.set(f"{sub.default_kp:.2f}")
        self.var_ti.set(sub.default_Ti)
        self.var_ti_text.set(f"{sub.default_Ti:.0f}")
        self._syncing = False

        self._update_needed_water_label()
        if run_now:
            self.execute_simulation()

    def _update_needed_water_label(self) -> None:
        try:
            v_ref = _parse_float(self.var_v_ref_text.get(), "prędkość zanurzania")
        except ValueError:
            v_ref = self.var_v_ref.get()
        v_ref = max(0.0, min(3.0, v_ref))
        vb_req = required_ballast_volume(self._current_sub, v_ref)
        self.var_needed_water.set(f"wymagana objętość wody: V_b,końcowe = {vb_req:.1f} m³")

    def _read_inputs(self) -> tuple[float, float, float, float, float, float]:
        v_ref = _parse_float(self.var_v_ref_text.get(), "prędkość zanurzania v*")
        h0 = _parse_float(self.var_h0_text.get(), "poziom początkowy h(0)")
        kp = _parse_float(self.var_kp_text.get(), "wzmocnienie kp")
        ti = _parse_float(self.var_ti_text.get(), "czas zdwojenia Ti")
        tsim = _parse_float(self.var_tsim_text.get(), "czas symulacji")
        tp = _parse_float(self.var_tp_text.get(), "okres próbkowania Tp")
        return v_ref, h0, kp, ti, tsim, tp

    def execute_simulation(self) -> None:
        """Waliduje parametry wejściowe, uruchamia symulację i odświeża KPI oraz wykresy."""
        sub = self._current_sub
        try:
            v_ref, h0, kp, ti, tsim, tp = self._read_inputs()
            result = simulate(sub=sub, v_ref=v_ref, kp=kp, Ti=ti, h0=h0, Tp=tp, Tsim=tsim)
        except ValueError as exc:
            messagebox.showerror("Błąd parametrów", str(exc))
            return

        self._last_result = result
        self._syncing = True
        self.var_v_ref.set(max(0.2, min(3.0, v_ref)))
        self.var_h0.set(max(0.0, min(sub.h_max, h0)))
        self.var_kp.set(max(0.01, min(0.50, kp)))
        self.var_ti.set(max(5.0, min(100.0, ti)))
        self.var_tsim.set(max(30.0, min(300.0, tsim)))
        self.var_tp.set(max(0.1, min(2.0, tp)))
        self._syncing = False
        self._update_needed_water_label()

        self.kpi_vars["target"].set(f"{result.Vb_target:.1f} m³")
        self.kpi_vars["final"].set(f"{result.Vb_final:.1f} m³")
        self.kpi_vars["error"].set(f"{result.e_final:+.2f} m³")
        self.kpi_vars["overshoot"].set(f"{result.overshoot_pct:.1f} %")
        self.kpi_vars["velocity"].set(f"{result.v_final:.2f} m/s")

        plot_results(self.figure, result, dark_mode=self.dark_mode)
        self.canvas.draw()

    def open_3d_simulation(self) -> Submarine3DWindow | None:
        """Otwiera lub odświeża okno z interaktywną symulacją łodzi podwodnej w 3D."""
        try:
            v_ref, h0, kp, ti, _tsim, tp = self._read_inputs()
        except ValueError as exc:
            messagebox.showerror("Błąd parametrów", str(exc))
            return None

        if self._win_3d is not None and self._win_3d.winfo_exists():
            self._win_3d.update_parameters(
                sub=self._current_sub,
                v_ref=v_ref,
                kp=kp,
                Ti=ti,
                h0=h0,
                Tp=tp,
            )
            self._win_3d.lift()
            return self._win_3d

        self._win_3d = Submarine3DWindow(
            parent=self,
            sub=self._current_sub,
            v_ref=v_ref,
            kp=kp,
            Ti=ti,
            h0=h0,
            Tp=tp,
        )
        return self._win_3d


def run_app() -> None:
    """Uruchamia pętlę główną aplikacji okienkowej."""
    app = SubmarineApp()
    app.mainloop()
