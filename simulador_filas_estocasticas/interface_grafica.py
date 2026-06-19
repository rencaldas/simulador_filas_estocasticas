from __future__ import annotations

import subprocess
import sys
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk


ROOT = Path(__file__).resolve().parent
SCRIPT = ROOT / "simulador_filas_estocasticas.py"


class SimuladorApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("Simulador de Filas Estocasticas")
        self.geometry("760x520")
        self.resizable(False, False)

        container = ttk.Frame(self, padding=18)
        container.pack(fill="both", expand=True)

        ttk.Label(
            container,
            text="Simulador de Eventos Discretos",
            font=("Segoe UI", 18, "bold"),
        ).pack(anchor="w")
        ttk.Label(
            container,
            text="Gera metricas, relatorio PDF e graficos PNG/PDF para M/M/1, M/M/c, autossimilaridade e Markov.",
            wraplength=700,
        ).pack(anchor="w", pady=(6, 16))

        actions = ttk.Frame(container)
        actions.pack(fill="x")
        ttk.Button(actions, text="Gerar simulacao", command=self.run_simulation).pack(side="left")
        ttk.Button(actions, text="Atualizar lista", command=self.refresh_files).pack(side="left", padx=8)

        self.status = tk.StringVar(value="Pronto para executar.")
        ttk.Label(container, textvariable=self.status).pack(anchor="w", pady=(16, 8))

        columns = ("arquivo", "tipo")
        self.tree = ttk.Treeview(container, columns=columns, show="headings", height=16)
        self.tree.heading("arquivo", text="Arquivo gerado")
        self.tree.heading("tipo", text="Tipo")
        self.tree.column("arquivo", width=560)
        self.tree.column("tipo", width=120)
        self.tree.pack(fill="both", expand=True)

        self.refresh_files()

    def run_simulation(self) -> None:
        self.status.set("Executando simulacao e gerando arquivos...")
        self.update_idletasks()
        try:
            result = subprocess.run(
                [sys.executable, str(SCRIPT)],
                cwd=str(ROOT),
                check=True,
                capture_output=True,
                text=True,
            )
        except subprocess.CalledProcessError as exc:
            self.status.set("Falha na execucao.")
            messagebox.showerror("Erro", exc.stderr or exc.stdout or str(exc))
            return
        self.status.set("Simulacao concluida. Graficos PNG/PDF e relatorio PDF atualizados.")
        self.refresh_files()
        messagebox.showinfo("Concluido", result.stdout or "Arquivos gerados com sucesso.")

    def refresh_files(self) -> None:
        for item in self.tree.get_children():
            self.tree.delete(item)
        files = sorted(
            [
                *ROOT.glob("*.pdf"),
                *ROOT.glob("*.txt"),
                *ROOT.glob("*.py"),
                *ROOT.glob("dados/*.csv"),
                *ROOT.glob("graficos/*.png"),
                *ROOT.glob("graficos/*.pdf"),
            ]
        )
        for path in files:
            self.tree.insert("", "end", values=(str(path.relative_to(ROOT)), path.suffix.lower().lstrip(".")))


if __name__ == "__main__":
    SimuladorApp().mainloop()
