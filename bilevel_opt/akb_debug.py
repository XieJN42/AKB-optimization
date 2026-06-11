import os, time, json
from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional
from collections import Counter
import numpy as np
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting

# --- Diagnostics with .log() support ---

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
import json, os, time

# Optional: whether Matplotlib is available
try:
    import matplotlib.pyplot as plt
    _HAS_MPL = True
except Exception:
    _HAS_MPL = False


def pick_representatives_by_objective(pop,
                                      prefer_nds=True,
                                      feas_eps=1e-12):
    """
    From the current population pop, select the solution with the smallest
    value for each objective (total M solutions).
    - Prefer solutions in the "feasible ∩ first non-dominated front"; if empty,
      fall back to "feasible"; if still empty, use the smallest CV.
    Returns: list[dict], each element contains idx, obj_index, F_row, CV, X_row
    """
    F = pop.get("F")
    X = pop.get("X")
    G = pop.get("G")   # shape=(N, n_constr) or None
    N, M = F.shape

    # Constraint feasibility and CV (pymoo's CV may already exist; compute a backup here)
    if G is None:
        feas = np.ones(N, dtype=bool)
        CV = np.zeros(N)
    else:
        viol = np.clip(G, 0.0, np.inf)
        CV = np.sum(viol, axis=1)
        feas = (CV <= feas_eps)

    # Candidate set priority: feasible ∩ ND1 -> feasible -> all (by smallest CV)
    cand_idx = np.arange(N)

    # Candidate one: feasible
    feas_idx = cand_idx[feas]

    # Candidate two: feasible and first front
    if prefer_nds and len(feas_idx) > 0:
        nds = NonDominatedSorting().do(F[feas_idx, :], only_non_dominated_front=True)
        feas_nd_idx = feas_idx[nds] if len(nds) > 0 else np.array([], dtype=int)
    else:
        feas_nd_idx = np.array([], dtype=int)

    def argmin_in(indices, col):
        """Find the global idx that minimizes F[:,col] among indices. Return None if empty."""
        if len(indices) == 0:
            return None
        j = int(np.argmin(F[indices, col]))
        return int(indices[j])

    reps = []
    for m in range(M):
        # Try three candidate sets in order
        idx = (argmin_in(feas_nd_idx, m) or
               argmin_in(feas_idx, m))
        if idx is None:
            # Among all, pick the one with smallest CV, then among those with CV close to min,
            # pick the one minimizing F[:,m] (to avoid relying solely on one individual)
            jcv = int(np.argmin(CV))
            near = np.where(CV <= CV[jcv] + 1e-16)[0]
            idx = int(near[np.argmin(F[near, m])])
        
        reps.append({
            "obj_index": m,
            "idx": idx,
            "F": F[idx].copy(),
            "CV": float(CV[idx]),
            "X": X[idx].copy()
        })
    return reps


@dataclass
class DiagnosticsConfig:
    enabled: bool = True
    print_failed_only: bool = True
    print_every: int = 50           # Print every _evaluate steps
    plot_enable: bool = True
    plot_dir: str = "debug_out"
    plots_per_gen: int = 3          # Max number of plots per generation
    save_json: bool = True          # Save e trajectories / failure details to JSON
    max_logs_per_eval: int = 2000   # Max number of lightweight logs cached per evaluation (prevents memory blow)


@dataclass
class Diagnostics:
    cfg: DiagnosticsConfig
    eval_count: int = 0
    gen_index: int = 0
    plots_left_this_gen: int = 0
    current_gen_records: List[Dict[str, Any]] = field(default_factory=list)

    # Lightweight log buffer (accumulated by .log() during one evaluation, attached and cleared in record_eval)
    _scratch_logs: List[Dict[str, Any]] = field(default_factory=list, init=False, repr=False)

    # Optional: evaluation id to tag .log() entries (if the outer code provides it)
    _current_eval_id: Optional[int] = field(default=None, init=False, repr=False)

    # ---------- lifecycle ----------
    def start_run(self):
        if not self.cfg.enabled:
            return
        if self.cfg.plot_enable and _HAS_MPL:
            os.makedirs(self.cfg.plot_dir, exist_ok=True)
        self.plots_left_this_gen = self.cfg.plots_per_gen

    def start_generation(self, gen_idx: int):
        if not self.cfg.enabled:
            return
        self.gen_index = gen_idx
        self.current_gen_records.clear()
        self.plots_left_this_gen = self.cfg.plots_per_gen
        self._scratch_logs.clear()
        self._current_eval_id = None

    # Optional: call before evaluating an individual in the outer loop to automatically attach eval_id to logs
    def set_eval_id(self, eval_id: Optional[int]):
        self._current_eval_id = eval_id

    # ---------- lightweight event logging ----------
    def log(self, axis: str, tag: str, **kv):
        """
        Record a lightweight diagnostic event (roots, segments, intersections, why, etc.).
        During the next record_eval, these events will be attached to that record['logs'] and then cleared.
        """
        if not self.cfg.enabled:
            return
        try:
            if len(self._scratch_logs) >= max(1, self.cfg.max_logs_per_eval):
                # After exceeding limit, record a truncation hint only once
                if not self._scratch_logs or self._scratch_logs[-1].get("__truncated__") is not True:
                    self._scratch_logs.append({
                        "ts": time.time(),
                        "gen": self.gen_index,
                        "axis": axis,
                        "tag": "__truncated__",
                        "note": f"logs > {self.cfg.max_logs_per_eval}, truncated",
                        "__truncated__": True
                    })
                return
            ev = {
                "ts": time.time(),
                "gen": self.gen_index,
                "axis": axis,
                "tag": tag,
                **kv
            }
            if self._current_eval_id is not None:
                ev["eval_id"] = self._current_eval_id
            self._scratch_logs.append(ev)
        except Exception:
            # Logging failures should not affect the main workflow
            pass

    def _drain_logs(self) -> List[Dict[str, Any]]:
        logs = self._scratch_logs
        self._scratch_logs = []
        self._current_eval_id = None
        return logs

    # ---------- per-evaluation record ----------
    def record_eval(self, rec: Dict[str, Any]):
        """
        rec: {
            'ok':bool, 'why':'inner|outer', 'outer_viol': ['g2','g3',...],
            'inner': {'axis':'VE/HE','reason':'interval_empty|no_grid|refine_fail', 'detail':{...}, 'trace':[...], 'meta':{...}},
            'x': list, 'F': list or None, 'G': list or None, 'id': int, 'WD': float, ...}
        """
        if not self.cfg.enabled:
            return

        self.eval_count += 1

        # Attach the lightweight logs of this evaluation to the record
        try:
            logs = self._drain_logs()
            if logs:
                rec = dict(rec)  # avoid modifying an external shared dict
                rec.setdefault("logs", logs)
        except Exception:
            pass

        self.current_gen_records.append(rec)

        # Print based on frequency
        try:
            should_print = (not self.cfg.print_failed_only) or (not rec.get('ok', False))
            if should_print and (self.eval_count % max(1, self.cfg.print_every) == 0):
                self._print_one_line(rec)
        except Exception:
            pass

        # Save JSON (optional)
        if self.cfg.save_json and (not rec.get('ok', False)):
            self._save_json(rec)

        # Plot (only for inner failures that have a trace)
        inner = rec.get('inner')
        if self.cfg.plot_enable and inner and inner.get('trace') and self.plots_left_this_gen > 0:
            self._plot_trace(inner)
            self.plots_left_this_gen -= 1

    def _print_one_line(self, rec: Dict[str, Any]):
        try:
            tag = f"[gen={self.gen_index:03d} eval={rec.get('id','?')}]"
            if rec.get('ok', False):
                wd = rec.get('WD')
                wd_txt = f"  WD={wd:.4f}" if isinstance(wd, (int, float)) else ""
                print(f"{tag} OK  F={rec.get('F')}{wd_txt}")
            else:
                why = rec.get('why')
                if why == 'inner':
                    axis = rec.get('inner', {}).get('axis')
                    reason = rec.get('inner', {}).get('reason')
                    print(f"{tag} FAIL(inner:{axis}:{reason}) outer_viol={rec.get('outer_viol')}")
                else:
                    print(f"{tag} FAIL(outer:{rec.get('outer_viol')})")
        except Exception:
            pass

    def _save_json(self, rec: Dict[str, Any]):
        try:
            os.makedirs(self.cfg.plot_dir, exist_ok=True)
            fn = os.path.join(self.cfg.plot_dir, f"gen{self.gen_index:03d}_eval{rec.get('id','?')}.json")
            with open(fn, "w", encoding="utf-8") as f:
                json.dump(rec, f, ensure_ascii=False, indent=2, default=str)
        except Exception:
            pass

    def _plot_trace(self, inner: Dict[str, Any]):
        if not _HAS_MPL:
            return
        try:
            axis = inner.get('axis')
            trace = inner.get('trace')  # list of dicts per e
            meta  = inner.get('meta', {})
            fn_base = f"gen{self.gen_index:03d}_{axis}_trace_{int(time.time()*1000)}.png"
            fp = os.path.join(self.cfg.plot_dir, fn_base)

            e = np.array([t.get('e', np.nan) for t in trace], float)

            def take(key, default=None):
                return [t.get(key, default) for t in trace]

            y_slope = take('c_slope')     # |Δm|-δ  (≤0 satisfied)
            y_theta = take('c_theta')     # θE-θmax (≤0 satisfied)
            y_arg   = take('c_arg')       # arg-cos(γmin) (≤0 satisfied)
            y_den   = take('c_denom')     # min(1-e cos α)-τ  (≥0 satisfied, we can plot as negative)
            y_qmin  = take('c_qmin')      # min(q)-qmin (≥0 satisfied)
            y_cl0   = take('c_clear0')    # clear α0 (≥0 satisfied)
            y_cl1   = take('c_clear1')    # clear α1 (≥0 satisfied)

            fig, axs = plt.subplots(3, 3, figsize=(12, 8))
            ax = axs.flat

            def plot(ax, y, title, h0=0.0):
                ax.plot(e, y, marker='.')
                ax.axhline(h0, linestyle='--')
                ax.set_title(title)
                ax.set_xlabel('e')

            plot(ax[0], y_slope,  '|Δm|-δ ≤ 0', 0.0)
            plot(ax[1], y_theta,  'θE-θmax ≤ 0', 0.0)
            plot(ax[2], y_arg,    'arg-cos(γmin) ≤ 0', 0.0)
            plot(ax[3], y_den,    'min(1-e cosα)-τ ≥ 0', 0.0)
            plot(ax[4], y_qmin,   'min(q)-qmin ≥ 0', 0.0)
            plot(ax[5], y_cl0,    'clear α0 ≥ 0', 0.0)
            plot(ax[6], y_cl1,    'clear α1 ≥ 0', 0.0)

            # The remaining two empty subplots show metadata
            ax[7].axis('off'); ax[8].axis('off')
            meta_txt = "meta:\n" + "\n".join([f"{k}={v}" for k, v in meta.items()])
            ax[7].text(0.0, 0.8, f"axis={axis}\n{meta_txt}",
                       fontsize=9, transform=ax[7].transAxes)

            fig.tight_layout()
            os.makedirs(self.cfg.plot_dir, exist_ok=True)
            fig.savefig(fp, dpi=140)
            plt.close(fig)
        except Exception:
            pass

    def summarize_and_reset(self):
        """Called at the end of each generation: print failure statistics and brief log summary."""
        if not self.cfg.enabled:
            return
        total = len(self.current_gen_records)
        ok = sum(1 for r in self.current_gen_records if r.get('ok'))
        inner = [r for r in self.current_gen_records if r.get('why')=='inner']
        outer = [r for r in self.current_gen_records if r.get('why')=='outer']
        # Count which outer g violated
        from collections import Counter
        viol = Counter()
        for r in outer:
            for g in r.get('outer_viol', []) or []:
                viol[g] += 1
        # Count inner failure reasons
        inner_reasons = Counter(r.get('inner', {}).get('reason','?') for r in inner)
        inner_axes = Counter(r.get('inner', {}).get('axis','?') for r in inner)

        print(f"[gen={self.gen_index:03d}] evals={total}  ok={ok}  inner_fail={len(inner)}  outer_fail={len(outer)}")
        if viol:
            print("  outer violations:", dict(viol))
        if inner_reasons:
            print("  inner axes:",dict(inner_axes), "  inner reasons:", dict(inner_reasons))

        # (Optional) simple log tag statistics
        tag_counter = Counter()
        for r in self.current_gen_records:
            for ev in r.get("logs", []) or []:
                if isinstance(r[r['why']], dict):
                    tag_counter[r[r['why']]['axis']+':'+ev.get("tag","?")] += 1
                else:
                    tag_counter[ev.get("tag","?")] += 1

        if tag_counter:
            top = dict(tag_counter.most_common(10))
            print("  log tags (top10):", top)

        empty_by_stage = Counter()
        for r in self.current_gen_records:
            if r.get("why") == "inner":
                logs = r.get("logs") or []
                # Search backwards for the last empty_after_* event of this evaluation
                for ev in reversed(logs):
                    tag = str(ev.get("tag",""))
                    if tag.startswith(("empty_after_", "empty_")):
                        empty_by_stage[tag] += 1
                        break

        if empty_by_stage:
            print(" empty by stage:", dict(empty_by_stage))
        
        # Clear data for this generation
        self.current_gen_records.clear()
        self.plots_left_this_gen = self.cfg.plots_per_gen
        self._scratch_logs.clear()
        self._current_eval_id = None


from pymoo.core.callback import Callback

# class AKBCallback(Callback):
#     def __init__(self, diag: Diagnostics):
#         super().__init__()
#         self.diag = diag
#         self.started = False
#         if self.diag.cfg.enabled:
#             self.diag.start_run()

#     def notify(self, algorithm):
#         # Beginning/end of each generation; pymoo only provides a moment,
#         # here we aggregate the previous generation's records by generation number.
#         gen = algorithm.n_gen
#         if not self.started:
#             self.started = True
#             self.diag.start_generation(gen)
#             return
#         # Generation switch: summarize previous generation
#         self.diag.summarize_and_reset()
#         self.diag.start_generation(gen)

@dataclass
class FrontRecorder:
    save_json: bool = True
    out_dir: str = "debug_out"
    latest: Dict[str, Any] = field(default_factory=dict)

    def capture(self, gen, pop):
        F = pop.get("F")
        X = pop.get("X")
        G = pop.get("G")
        META = pop.get("meta")   # each element is a dict (from out["meta"] in _evaluate)

        # Indices of the first non-dominated front (using pymoo's built‑in method)
        # try:
        #     nd_idx = pop.get("opt")  # Not available in some versions; fallback:
        #     
        #     if nd_idx is None:
        #         raise Exception
        #     
        #     nd_idx = [ind.get("index") for ind in nd_idx if ind is not None]   # Behavior differs by version; if error go to fallback
        #     
        #     if len(nd_idx)==0:
        #         raise Exception 
        #         
        # except Exception:
        #         nd = NonDominatedSorting().do(F, only_non_dominated_front=True)
        #         nd_idx = list(map(int, nd))
        nd = NonDominatedSorting().do(F, only_non_dominated_front=True)
        nd_idx = list(map(int, nd))
        if len(nd_idx) == 0:
            # Do not overwrite previous generation
            return self.latest

        items = []
        for i in nd_idx:
            meta_i = META[i] if META is not None else {}
            cv_i = float(np.sum(np.clip(G[i], 0.0, np.inf))) if G is not None else 0.0
            items.append({
                "idx": int(i),
                "X": X[i].tolist(),
                "F": F[i].tolist(),
                "CV": cv_i,
                # Inner details
                "X_OTHER":meta_i
            })

        self.latest = {"gen": int(gen), "size": len(items), "items": items}

        if self.save_json:
            os.makedirs(self.out_dir, exist_ok=True)
            fn = os.path.join(self.out_dir, f"front_gen{gen:03d}.json")
            with open(fn, "w", encoding="utf-8") as f:
                json.dump(self.latest, f, ensure_ascii=False, indent=2)

        return self.latest

class AKBCallback(Callback):
    def __init__(self, diag: Diagnostics, recorder: FrontRecorder | None = None, fwhm_aims=False, print_fail=False):
        super().__init__()
        self.diag = diag
        self.recorder = recorder
        self._last_gen = None
        self.fwhm_aims=fwhm_aims
        self.print_fail=print_fail

    def notify(self, algorithm):
        gen = int(getattr(algorithm, "n_gen", 0))
        # First generation: start_generation
        if self.diag:
            if self._last_gen is None:
                self.diag.start_generation(gen)
            # Generation switch: summarize previous generation and clear, then start new generation
            elif gen != self._last_gen:
                self.diag.summarize_and_reset()
                self.diag.start_generation(gen)
        self._last_gen = gen

        # —— Each generation: pick four representative optimal solutions (one per objective) ——
        pop = algorithm.pop
        reps = pick_representatives_by_objective(pop, prefer_nds=True, feas_eps=1e-12)

        # Simple console print (aligned with the same generation number as pymoo's line)
        num_count=0
        for r in reps:
            j = r["obj_index"]; idx = r["idx"]; F = r["F"]; CV = r["CV"]
            if CV>0:
                if num_count<=0 and self.print_fail:
                    pVH, qVH, thVH, qHH, thHH, s12, LHH, LVH=r["X"]
                    d12=5e-3
                    pHH = pVH + LVH / 2 + LHH / 2 + d12 + s12
                    print(f"pVH={pVH*1e3:.2f},qVH={qVH*1e3:.2f}, thVH={thVH*1e3:.2f}, qHH={qHH*1e3:.2f}, thHH={thHH*1e3:.2f}, pHH={pHH*1e3:.2f}, LHH={LHH*1e3:.2f}, LVH={LVH*1e3:.2f}")
                num_count+=1
                continue
            if self.fwhm_aims:
                print(f"[gen={gen:03d}] rep[f{j}] idx={idx}  F={F}  CV={CV:.1e}")
                print(f"V: FWHM={F[0]:01f};  H: FWHM={F[1]:01f}")                
            else:
                fs = [1/F[0], -F[1]*1e3, 1/F[2], -F[3]*1e3]
                print(f"[gen={gen:03d}] rep[f{j}] idx={idx}  F={F}  CV={CV:.1e}")
                print(f"V: NA={fs[1]:03f}mrad, M={fs[0]:01f};  H: NA={fs[3]:03f}mrad, M={fs[2]:01f}")
                # print(f"F:{F}, shape:{F.shape}")
                fwhm_v=max(10*1e3*F[0], -0.88*1.24*1e-1/F[1])
                fwhm_h=max(20*1e3*F[2], -0.88*1.24*1e-1/F[3])
                print(f"V: FWHM={fwhm_v:01f};  H: FWHM={fwhm_h:01f}")
            # f1 = np.max(10*1e-6*f1v, -0.88*1.24*1e-10/f2v)
            # f2 = np.max(100*1e-6*f3h, -0.88*1.24*1e-10/f4h)

        if self.recorder is not None:
            if pop is not None and len(pop) > 0 and pop.get("F") is not None and len(pop.get("F")) > 0:
                latest = self.recorder.capture(gen, algorithm.pop)
                # Convenient access via res.algorithm:
                algorithm.__dict__["latest_front"] = latest
        
        # Record into diag (structured, for later inspection)
        if self.diag and self.diag.cfg.enabled:
            self.diag.log("POP", "representatives",
                          gen=int(gen),
                          items=[{"j":int(r["obj_index"]),
                                  "idx":int(r["idx"]),
                                  "F":r["F"].tolist(),
                                  "CV":float(r["CV"])}
                                 for r in reps])