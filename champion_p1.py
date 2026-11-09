"""Champion del Proyecto 1 (scorecard SolCredit), congelado.

Carga champion_p1/champion_p1.json, exportado por la sección A.5 del notebook
D2_Scorecard_SolCredit_V5, y reproduce el score, la PD, el grado y las razones de
rechazo sin volver a correr el notebook ni reajustar nada.

Uso en el notebook del Proyecto 2:

    from champion_p1 import Champion
    champ = Champion.cargar("champion_p1/champion_p1.json")
    oot = pd.read_csv("solcredit_oot_2024Q1_2025Q2.csv")
    oot["score_champion"] = champ.score(oot)
    oot["pd_champion"]    = champ.pd(oot)
    oot["aprobado"]       = oot["score_champion"] >= champ.cutoff
    razones = champ.razones(oot, n=3)

Requiere solo numpy y pandas. Las columnas de entrada son las del archivo original
(bureau_score, utilization_ratio, debt_to_income, monthly_income_mxn, product, age,
employment_type).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


class Champion:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.variables: list[str] = cfg["variables"]
        self.bins: dict = cfg["bins"]
        self.sin_historial: str = cfg["bin_sin_historial"]
        esc = cfg["escala"]
        self.factor, self.offset = esc["factor"], esc["offset"]
        self.intercepto = cfg["logit"]["intercepto"]
        self.coef = cfg["logit"]["coeficientes"]
        dec = cfg["decision"]
        self.cutoff: int = dec["cutoff_recomendado"]
        self.cutoff_alternativo: int = dec["cutoff_alternativo"]
        self.cortes_grado: list[int] = dec["cortes_grado"]
        self.grados: list[str] = dec["grados"]
        tp = pd.DataFrame(cfg["tabla_puntos"])
        self.puntos = {v: g.set_index("bin")["puntos"].to_dict() for v, g in tp.groupby("variable")}
        self.puntos_max = {v: max(p.values()) for v, p in self.puntos.items()}
        self.puntos_exactos = {v: g.set_index("bin")["puntos_exactos"].to_dict() for v, g in tp.groupby("variable")}
        self.puntos_exactos_max = {v: max(p.values()) for v, p in self.puntos_exactos.items()}

    # ------------------------------------------------------------------ carga
    @classmethod
    def cargar(cls, ruta: str | Path = "champion_p1/champion_p1.json") -> "Champion":
        with open(ruta, encoding="utf-8") as f:
            return cls(json.load(f))

    # ------------------------------------------------------------------ bins
    def asignar_bin(self, data: pd.DataFrame, col: str) -> pd.Series:
        """Misma lógica que asignar_bin() del notebook (2.4)."""
        spec = self.bins[col]
        if spec["tipo"] == "cat":
            return data[col].map(spec["mapa"]).fillna("nivel no visto").astype(str)
        edges = [-np.inf] + spec["cortes"] + [np.inf]
        b = pd.cut(data[col], edges, right=False, labels=spec["etiquetas"]).astype(object)
        if spec["missing"]:
            b = b.where(data[col].notna(), spec["missing"])
        if spec["solo_historial"]:
            b = b.where(data["bureau_score"].notna(), self.sin_historial)
        return b.astype(str)

    def woe(self, data: pd.DataFrame) -> pd.DataFrame:
        """Matriz woe_<var>; un bin sin WOE de train recibe 0 (igual que aplicar_woe)."""
        out = pd.DataFrame(index=data.index)
        for col in self.variables:
            out[f"woe_{col}"] = self.asignar_bin(data, col).map(self.bins[col]["woe"]).fillna(0.0).astype(float)
        return out

    # ------------------------------------------------------------------ score
    def detalle(self, data: pd.DataFrame) -> pd.DataFrame:
        """Puntos enteros por variable y score total (igual que score(detalle=True))."""
        out = pd.DataFrame(index=data.index)
        for col in self.variables:
            b = self.asignar_bin(data, col)
            if self.bins[col]["tipo"] == "cat":
                b = b.where(b.isin(self.puntos[col]), "nivel no visto")
            p = b.map(self.puntos[col])
            if p.isna().any():
                raise ValueError(f"Bins sin puntos en {col}: {sorted(set(b[p.isna()]))}")
            out[col] = p.astype(int).to_numpy()
        out["score"] = out[self.variables].sum(axis=1)
        return out

    def score(self, data: pd.DataFrame) -> pd.Series:
        return self.detalle(data)["score"]

    # ------------------------------------------------------------------ PD
    def pd(self, data: pd.DataFrame) -> np.ndarray:
        """PD del modelo logístico congelado (la que se usó para calibración y economía)."""
        w = self.woe(data)
        z = self.intercepto + sum(self.coef[v] * w[f"woe_{v}"] for v in self.variables)
        return (1 / (1 + np.exp(-z))).to_numpy()

    def pd_desde_score(self, s) -> np.ndarray:
        """PD implícita en la escala (PDO 20, 600 = 30:1)."""
        return 1 / (1 + np.exp((np.asarray(s, dtype=float) - self.offset) / self.factor))

    # ------------------------------------------------------------------ decisión
    def grado(self, s) -> pd.Series:
        """Escala propuesta en 5.7: R (rechazo) y F..A."""
        return pd.cut(pd.Series(s), [-np.inf] + self.cortes_grado + [np.inf], right=False, labels=self.grados)

    def razones(self, data: pd.DataFrame, n: int = 3) -> pd.DataFrame:
        """Top-n razones de rechazo con la política del reporte P1 (§3.4):
        puntos perdidos contra el máximo de cada variable; empates se rompen con los puntos
        exactos; las variables de `excluir_de_razones` (edad) nunca se comunican."""
        variables = [v for v in self.variables if v not in self.cfg["excluir_de_razones"]]
        enteros, exactos = {}, {}
        for v in variables:
            b = self.asignar_bin(data, v)
            if self.bins[v]["tipo"] == "cat":
                b = b.where(b.isin(self.puntos[v]), "nivel no visto")
            enteros[v] = (self.puntos_max[v] - b.map(self.puntos[v])).to_numpy(dtype=float)
            exactos[v] = (self.puntos_exactos_max[v] - b.map(self.puntos_exactos[v])).to_numpy(dtype=float)
        E = np.column_stack([enteros[v] for v in variables])
        X = np.column_stack([exactos[v] for v in variables])
        # orden por renglón: primero puntos enteros perdidos, luego puntos exactos perdidos
        orden =np.array([np.lexsort((-X[i], -E[i]))[:n] for i in range(len(E))]).reshape(len(E), n)
        cols = np.array(variables)
        filas = np.arange(len(E))[:, None]
        out = pd.DataFrame(cols[orden], index=data.index, columns=[f"razon_{i + 1}" for i in range(n)])
        perd = E[filas, orden]
        for i in range(n):
            out[f"puntos_perdidos_{i + 1}"] = perd[:, i].astype(int)
            # una variable que no perdió puntos no es razón de rechazo
            out.loc[perd[:, i] <= 0, f"razon_{i + 1}"] = None
        return out
