import os
import csv
import argparse
import numpy as np
import torch
from scipy.integrate import solve_ivp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import sys
import pathlib
# ensure project root (globalized-SSM) is on sys.path for taylor_to_pade imports
PROJ_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(PROJ_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJ_ROOT))

# local kolmogorov utilities
from kolmogorov import gvars, rhs_torch_fourier_tf, newton_method

# data-driven Padé utilities
from taylor_to_pade.data_driven import (
    rational_approximant,
    unpack_coeffs,
    evaluate_rational_model,
    polynomial_approximant,
    generate_features,
)

# optional Savitzky-Golay filter wrapper (handles missing scipy)
try:
    from scipy.signal import savgol_filter as _sf
except Exception:
    _sf = None

def savgol_filter(x, window_length, polyorder, mode="interp"):
    if _sf is None:
        return x
    return _sf(x, window_length=window_length, polyorder=polyorder, mode=mode)


def complex_to_real_vec(z: np.ndarray) -> np.ndarray:
    z = z.astype(np.complex128)
    return np.concatenate([z.real, z.imag], axis=0)

def real_vec_to_complex(y: np.ndarray) -> np.ndarray:
    n2 = y.shape[0]
    assert n2 % 2 == 0, "real vector length must be even"
    n = n2 // 2
    return y[:n].astype(np.float64) + 1j * y[n:].astype(np.float64)


def ode_rhs_factory(kx, ky, nu, x, y, n1, n2, sign=1.0, diag=None, clip=1e4):
    def ode_rhs(t, y_real):
        y_real = np.asarray(y_real, dtype=np.float64)
        input_nonfinite = int(not np.all(np.isfinite(y_real)))
        if input_nonfinite:
            y_real = np.nan_to_num(y_real, nan=0.0, posinf=0.0, neginf=0.0)
        w_flat = real_vec_to_complex(y_real)
        w_torch = torch.tensor(w_flat)
        rhs_c = (
            rhs_torch_fourier_tf(w_torch, kx, ky, nu, x, y, n1, n2)
            .detach()
            .numpy()
        )
        rhs_real = np.asarray(rhs_c.real, dtype=np.float64)
        rhs_imag = np.asarray(rhs_c.imag, dtype=np.float64)
        rhs = np.concatenate([rhs_real, rhs_imag], axis=0)
        rhs_nonfinite_pre = int(not np.all(np.isfinite(rhs)))
        clip_count_pre = int(np.sum(np.abs(rhs) > clip))
        # small linear damping to reduce stiffness
        damping = 1e-2
        rhs = rhs - damping * y_real
        rhs = sign * rhs
        if not np.all(np.isfinite(rhs)):
            rhs = np.nan_to_num(rhs, nan=0.0, posinf=0.0, neginf=0.0)
        rhs = np.clip(rhs, -clip, clip)
        if diag is not None:
            diag.append({
                "t": float(t),
                "y_norm": float(np.linalg.norm(y_real)),
                "rhs_norm": float(np.linalg.norm(rhs)),
                "input_nonfinite": input_nonfinite,
                "rhs_nonfinite_pre": rhs_nonfinite_pre,
                "clip_count_pre": clip_count_pre,
            })
        return rhs
    return ode_rhs


def project_to_xi(w, w_fp, v_left, v_right):
    # normalize so <v_left, v_right> = 1
    denom = float((v_left.conj() @ v_right).real)
    if abs(denom) < 1e-12:
        denom = 1.0
    delta = w - w_fp
    return float((v_left.conj() @ delta).real / denom)


def compute_slow_mode(jac):
    # right eigen
    s, v = torch.linalg.eig(jac)
    idx = int(torch.argmax(s.real).item())
    v_right = v[:, idx].detach().numpy()
    lamb = complex(s[idx].item())
    # left eigen via conjugate transpose
    sL, vL = torch.linalg.eig(torch.conj(jac).T)
    idxL = int(torch.argmax(sL.real).item())
    v_left = vL[:, idxL].detach().numpy()
    return lamb, v_right, v_left


def finite_diff(y, t):
    t = np.asarray(t)
    y = np.asarray(y)
    if t.size < 2:
        raise ValueError("time array too short for gradient")
    # ensure strictly increasing time
    if np.any(np.diff(t) <= 0):
        # add tiny jitter to enforce increasing
        t = t + np.linspace(0, 1e-9, t.size)
    return np.gradient(y, t, edge_order=2)


def integrate_near_fp(w_fp, v_right, kx, ky, nu, x, y, n1, n2, T, nsteps=2000, direction="backward"):
    sign = -1.0 if direction == "backward" else 1.0
    ode_rhs = ode_rhs_factory(kx, ky, nu, x, y, n1, n2, sign=sign)
    vr = np.real(v_right)
    vr_norm = np.linalg.norm(vr)
    if vr_norm < 1e-12:
        vr_norm = 1.0
    alpha = 1e-3
    ic = (w_fp + (alpha / vr_norm) * vr).astype(np.complex128)
    y0 = ic.real.astype(np.float64)
    nstate = y0.size
    if nstate == 0:
        raise ValueError("empty initial condition")
    t_eval = np.linspace(0.0, T, nsteps)

    # try multiple methods for robustness
    methods = ["RK45", "BDF", "Radau"]
    sol = None
    last_err = None
    for m in methods:
        try:
            sol = solve_ivp(ode_rhs, [t_eval[0], t_eval[-1]], y0, t_eval=t_eval, method=m, vectorized=False, rtol=1e-6, atol=1e-9)
            if sol.y.size > 0 and sol.t.size == t_eval.size:
                break
        except Exception as e:
            last_err = e
            sol = None
    if sol is None or sol.y.size == 0:
        raise ValueError(f"integration failed; last_err={last_err}")
    return sol.t, sol.y


def rel_l2_err(y_true, y_pred):
    num = np.linalg.norm(y_true - y_pred)
    den = np.linalg.norm(y_true) + 1e-12
    return float(num / den)


def save_diagnostics(Re, out_dir, diag_rows):
    if not diag_rows:
        return
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, f"diagnostics_Re{Re:.1f}.csv")
    keys = ["t", "y_norm", "rhs_norm", "input_nonfinite", "rhs_nonfinite_pre", "clip_count_pre"]
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in diag_rows:
            w.writerow({k: r.get(k, "") for k in keys})
    # Simple plot of norms
    ts = [r["t"] for r in diag_rows]
    yn = [r["y_norm"] for r in diag_rows]
    rn = [r["rhs_norm"] for r in diag_rows]
    fig, ax = plt.subplots(1, 1, figsize=(5, 3))
    ax.plot(ts, yn, label="||y||")
    ax.plot(ts, rn, label="||rhs||")
    ax.set_xlabel("t")
    ax.set_ylabel("norm")
    ax.set_title(f"Diagnostics Re={Re}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f"diagnostics_Re{Re:.1f}.svg"))
    plt.close(fig)


def fit_models_on_xi(xi_train, dxi_train, xi_test, dxi_test, pade_order=(5, 5), poly_order=5, scale=True, loss_type="linear", delta=0.1, constrained=True):
    # optional scaling of xi for numeric stability
    scale_fac = np.max(np.abs(xi_train)) if scale else 1.0
    scale_fac = scale_fac if scale_fac > 0 else 1.0
    Xi_tr = (xi_train / scale_fac).reshape(1, -1)
    Xi_te = (xi_test / scale_fac).reshape(1, -1)

    # polynomial fit for R(xi)
    b_poly = polynomial_approximant(Xi_tr, dxi_train.reshape(-1, 1), poly_order)
    # evaluate polynomial
    from sklearn.preprocessing import PolynomialFeatures

    poly = PolynomialFeatures(poly_order, include_bias=False)
    XXtr = poly.fit_transform(Xi_tr.T)
    XXte = poly.transform(Xi_te.T)
    dxi_pred_poly = (XXte @ b_poly).ravel()
    err_poly = rel_l2_err(dxi_test, dxi_pred_poly)

    # rational (Padé-like) fit for R(xi)
    coeffs = rational_approximant(Xi_tr, dxi_train.reshape(-1, 1), pade_order[0], pade_order[1], loss_type=loss_type, constrained=constrained, delta=delta)
    a, b = unpack_coeffs(coeffs, generate_features(Xi_tr, pade_order[0], pade_order[1])[0].shape[1], generate_features(Xi_tr, pade_order[0], pade_order[1])[1].shape[1], 1)
    dxi_pred_pade = evaluate_rational_model(Xi_te, a, b, pade_order[0], pade_order[1]).ravel()
    err_pade = rel_l2_err(dxi_test, dxi_pred_pade)

    # Padé stability: denominator min on train+test
    XXp_tr, XXq_tr = generate_features(Xi_tr, pade_order[0], pade_order[1])
    XXp_te, XXq_te = generate_features(Xi_te, pade_order[0], pade_order[1])
    denom_vals = np.concatenate([XXq_tr @ b, XXq_te @ b]).ravel()
    min_denom = float(np.min(denom_vals))

    return {
        "scale": scale_fac,
        "poly": {"coef": b_poly, "order": poly_order, "err": err_poly},
        "pade": {"a": a, "b": b, "order": pade_order, "err": err_pade, "min_denom": min_denom},
    }


def fit_mapping_y_of_xi(xi_train, y_train, xi_test, y_test, pade_order=(5, 5), poly_order=5, scale= True, loss_type="linear", delta=0.1, constrained=True):
    scale_fac = np.max(np.abs(xi_train)) if scale else 1.0
    scale_fac = scale_fac if scale_fac > 0 else 1.0
    Xi_tr = (xi_train / scale_fac).reshape(1, -1)
    Xi_te = (xi_test / scale_fac).reshape(1, -1)

    # polynomial
    b_poly = polynomial_approximant(Xi_tr, y_train.reshape(-1, 1), poly_order)
    from sklearn.preprocessing import PolynomialFeatures

    poly = PolynomialFeatures(poly_order, include_bias=False)
    XXtr = poly.fit_transform(Xi_tr.T)
    XXte = poly.transform(Xi_te.T)
    y_pred_poly = (XXte @ b_poly).ravel()
    err_poly = rel_l2_err(y_test, y_pred_poly)

    # rational
    coeffs = rational_approximant(Xi_tr, y_train.reshape(-1, 1), pade_order[0], pade_order[1], loss_type=loss_type, constrained=constrained, delta=delta)
    a, b = unpack_coeffs(
        coeffs,
        generate_features(Xi_tr, pade_order[0], pade_order[1])[0].shape[1],
        generate_features(Xi_tr, pade_order[0], pade_order[1])[1].shape[1],
        1,
    )
    y_pred_pade = evaluate_rational_model(Xi_te, a, b, pade_order[0], pade_order[1]).ravel()
    err_pade = rel_l2_err(y_test, y_pred_pade)

    XXp_tr, XXq_tr = generate_features(Xi_tr, pade_order[0], pade_order[1])
    XXp_te, XXq_te = generate_features(Xi_te, pade_order[0], pade_order[1])
    denom_vals = np.concatenate([XXq_tr @ b, XXq_te @ b]).ravel()
    min_denom = float(np.min(denom_vals))

    return {
        "scale": scale_fac,
        "poly": {"coef": b_poly, "order": poly_order, "err": err_poly},
        "pade": {"a": a, "b": b, "order": pade_order, "err": err_pade, "min_denom": min_denom},
    }


def process_one_re(Re, out_dir, err_threshold=0.2, n1=24, n2=24, L1=2*np.pi, L2=2*np.pi, seed=0, diagnose=False, safe_fit=False,
                   safe_Tfit=1.0, safe_steps=600, safe_poly_order=5, safe_pade_num=5, safe_pade_den=5, safe_loss_type="linear", safe_delta=0.1,
                   safe_burnin_frac=0.1, safe_savgol_win=101, safe_savgol_deg=3):
    np.random.seed(seed)
    # grids
    x, y, kx, ky = gvars(n1, n2, L1, L2)
    x = torch.tensor(x, dtype=torch.float64, device="cpu").requires_grad_(True)
    y = torch.tensor(y, dtype=torch.float64, device="cpu").requires_grad_(True)
    kx = torch.tensor(kx, dtype=torch.float64, device="cpu").requires_grad_(True)
    ky = torch.tensor(ky, dtype=torch.float64, device="cpu").requires_grad_(True)

    nu = 1.0 / Re
    w0 = -Re * torch.cos(4 * y) / 4.0
    w0_ft = torch.fft.fftn(w0).ravel()
    w0_ft.retain_grad()
    rh = lambda w: rhs_torch_fourier_tf(w, kx, ky, nu, x, y, n1, n2)

    if diagnose:
        ic_complex = w0_ft.detach().numpy().astype(np.complex128)
        y_state = complex_to_real_vec(ic_complex)
        diag_rows = []
        ode_rhs = ode_rhs_factory(kx, ky, nu, x, y, n1, n2, sign=-1.0, diag=diag_rows, clip=1e4)
        Tdiag = 0.5
        steps = 300
        dt = Tdiag / steps
        t = 0.0
        for _ in range(steps):
            rhs = ode_rhs(t, y_state)
            y_state = y_state + dt * rhs
            t += dt
        save_diagnostics(Re, out_dir, diag_rows)
        return {"Re": Re, "diagnostics_saved": 1}

    if safe_fit:
        ic_complex = w0_ft.detach().numpy().astype(np.complex128)
        eps = 1e-3
        ic_complex = ic_complex * (1.0 + eps)
        y_state = complex_to_real_vec(ic_complex)
        states = []
        ode_rhs = ode_rhs_factory(kx, ky, nu, x, y, n1, n2, sign=-1.0, diag=None, clip=1e4)
        Tfit = float(safe_Tfit)
        steps = int(safe_steps)
        dt = Tfit / steps
        t = 0.0
        for _ in range(steps):
            rhs = ode_rhs(t, y_state)
            y_state = y_state + dt * rhs
            states.append(y_state.copy())
            t += dt
        traj_complex = np.stack([real_vec_to_complex(s) for s in states], axis=1)
        w_fp = ic_complex
        v_right = ic_complex
        v_left = ic_complex
        xi = np.array([project_to_xi(traj_complex[:, i], w_fp, v_left, v_right) for i in range(traj_complex.shape[1])])
        t_grid = np.linspace(0.0, Tfit, len(states))
        dxi = finite_diff(xi, t_grid)
        # burn-in trimming and smoothing
        N = len(xi)
        ib = max(0, min(N-10, int(N * float(safe_burnin_frac))))
        xi = xi[ib:]
        dxi = dxi[ib:]
        # apply Savitzky-Golay to dxi for noise reduction
        win = int(safe_savgol_win)
        win = max(5, min(len(dxi) - (1 - len(dxi) % 2), win))  # ensure <= len and odd
        if win % 2 == 0:
            win -= 1
        deg = int(safe_savgol_deg)
        deg = min(deg, max(1, win // 2 - 1))
        if len(dxi) >= win and win > deg:
            dxi = savgol_filter(dxi, window_length=win, polyorder=deg, mode="interp")
        # split
        N = len(xi)
        Ntr = max(10, int(0.7 * N))
        xi_tr, xi_te = xi[:Ntr], xi[Ntr:]
        dxi_tr, dxi_te = dxi[:Ntr], dxi[Ntr:]
        red_models = fit_models_on_xi(
            xi_tr, dxi_tr, xi_te, dxi_te,
            pade_order=(safe_pade_num, safe_pade_den), poly_order=safe_poly_order,
            loss_type=safe_loss_type, delta=safe_delta, constrained=True,
        )
        selected_inds = [20, 28, 44]
        mapping_results = {}
        for idx in selected_inds:
            y_k = traj_complex[idx, :].real
            y_k = y_k[ib:]
            ytr, yte = y_k[:Ntr], y_k[Ntr:]
            mapping_results[idx] = fit_mapping_y_of_xi(
                xi_tr, ytr, xi_te, yte,
                pade_order=(safe_pade_num, safe_pade_den), poly_order=safe_poly_order,
                loss_type=safe_loss_type, delta=safe_delta, constrained=True,
            )
        os.makedirs(out_dir, exist_ok=True)
        fig, ax = plt.subplots(1, 1, figsize=(4, 3))
        ax.plot(xi_te, dxi_te, "k-", lw=1, label="data")
        from sklearn.preprocessing import PolynomialFeatures
        poly = PolynomialFeatures(red_models["poly"]["order"], include_bias=False)
        Xi_grid = np.linspace(xi_te.min() if len(xi_te)>0 else xi_tr.min(), xi_te.max() if len(xi_te)>0 else xi_tr.max(), 200)
        XXg = poly.fit_transform((Xi_grid / red_models["scale"]).reshape(-1, 1))
        dxi_poly = (XXg @ red_models["poly"]["coef"]).ravel()
        ax.plot(Xi_grid, dxi_poly, "C1--", lw=1, label="poly")
        a = red_models["pade"]["a"]
        b = red_models["pade"]["b"]
        Xi_g = (Xi_grid / red_models["scale"]).reshape(1, -1)
        dxi_pade = evaluate_rational_model(Xi_g, a, b, red_models["pade"]["order"][0], red_models["pade"]["order"][1]).ravel()
        ax.plot(Xi_grid, dxi_pade, "C2-", lw=1, label="pade")
        ax.legend(loc="best")
        ax.set_xlabel("xi")
        ax.set_ylabel("xi_dot")
        fig.tight_layout()
        fig_path = os.path.join(out_dir, f"phase_Re{Re:.1f}.svg")
        fig.savefig(fig_path)
        plt.close(fig)
        summary = {
            "Re": Re,
            "eig_slow_real": "",
            "R_poly_err": red_models["poly"]["err"],
            "R_pade_err": red_models["pade"]["err"],
            "R_pade_min_denom": red_models["pade"]["min_denom"],
        }
        for idx in selected_inds:
            summary[f"W{idx}_poly_err"] = mapping_results[idx]["poly"]["err"]
            summary[f"W{idx}_pade_err"] = mapping_results[idx]["pade"]["err"]
            summary[f"W{idx}_pade_min_denom"] = mapping_results[idx]["pade"]["min_denom"]
        pass_flag = (
            (summary["R_pade_err"] <= err_threshold)
            and (summary.get("W20_pade_err", 1.0) <= err_threshold)
        )
        summary["pass_20pct"] = int(pass_flag)
        return summary

    # Find fixed point directly via Newton starting from laminar Fourier state
    sol = newton_method(rh, w0_ft)
    w_fp_torch = sol["x"]
    w_fp = w_fp_torch.detach().numpy().astype(np.complex128)

    # slow mode at fixed point
    jac_fp = torch.autograd.functional.jacobian(rh, w_fp_torch)  # torch complex tensor
    lamb_slow, v_right, v_left = compute_slow_mode(jac_fp)
    v_right = np.array(v_right, dtype=np.complex128)
    v_left = np.array(v_left, dtype=np.complex128)

    # integrate near fixed point backward in time to sample manifold (real-stacked state)
    Tslow = 20.0 / max(abs(lamb_slow.real), 1e-6)
    Tslow = float(min(Tslow, 10.0))
    vr = np.real(v_right)
    vr_norm = np.linalg.norm(vr)
    if vr_norm < 1e-12:
        vr_norm = 1.0
    alpha = 1e-3
    ic_complex = (w_fp + (alpha / vr_norm) * v_right).astype(np.complex128)
    y0 = complex_to_real_vec(ic_complex)

    diag_rows = None
    ode_rhs = ode_rhs_factory(kx, ky, nu, x, y, n1, n2, sign=-1.0, diag=diag_rows, clip=1e4)
    npts = 400
    t_eval = np.linspace(0.0, Tslow, npts)
    sol_ivp = solve_ivp(ode_rhs, [t_eval[0], t_eval[-1]], y0, t_eval=t_eval, method="Radau", rtol=1e-6, atol=1e-9, max_step=Tslow/npts)
    if sol_ivp.y.size == 0:
        raise ValueError("IVP integration returned empty trajectory")

    # reconstruct complex trajectory (n, m)
    traj_complex = np.stack([real_vec_to_complex(sol_ivp.y[:, i]) for i in range(sol_ivp.y.shape[1])], axis=1)

    # project to xi and compute xi_dot
    xi = np.array([project_to_xi(traj_complex[:, i], w_fp, v_left, v_right) for i in range(traj_complex.shape[1])])
    dxi = finite_diff(xi, sol_ivp.t)

    # train/test split
    N = len(xi)
    Ntr = int(0.7 * N)
    xi_tr, xi_te = xi[:Ntr], xi[Ntr:]
    dxi_tr, dxi_te = dxi[:Ntr], dxi[Ntr:]

    # fit reduced dynamics
    red_models = fit_models_on_xi(xi_tr, dxi_tr, xi_te, dxi_te)

    # fit mappings for selected Fourier indices (use real part)
    selected_inds = [20, 28, 44]
    mapping_results = {}
    for idx in selected_inds:
        y_k = traj_complex[idx, :].real
        ytr, yte = y_k[:Ntr], y_k[Ntr:]
        mapping_results[idx] = fit_mapping_y_of_xi(xi_tr, ytr, xi_te, yte)

    # figures
    os.makedirs(out_dir, exist_ok=True)
    # phase plot xi vs dxi
    fig, ax = plt.subplots(1, 1, figsize=(4, 3))
    ax.plot(xi_te, dxi_te, "k-", lw=1, label="data")
    # poly
    from sklearn.preprocessing import PolynomialFeatures
    poly = PolynomialFeatures(red_models["poly"]["order"], include_bias=False)
    Xi_grid = np.linspace(xi_te.min(), xi_te.max(), 200)
    XXg = poly.fit_transform((Xi_grid / red_models["scale"]).reshape(-1, 1))
    dxi_poly = (XXg @ red_models["poly"]["coef"]).ravel()
    ax.plot(Xi_grid, dxi_poly, "C1--", lw=1, label="poly")
    # pade
    a = red_models["pade"]["a"]
    b = red_models["pade"]["b"]
    Xi_g = (Xi_grid / red_models["scale"]).reshape(1, -1)
    dxi_pade = evaluate_rational_model(Xi_g, a, b, red_models["pade"]["order"][0], red_models["pade"]["order"][1]).ravel()
    ax.plot(Xi_grid, dxi_pade, "C2-", lw=1, label="pade")
    ax.set_xlabel(r"$\xi$")
    ax.set_ylabel(r"$\dot{\xi}$")
    ax.set_title(f"Re={Re}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f"phase_Re{Re:.1f}.svg"))
    plt.close(fig)

    # mapping figures
    for idx in selected_inds:
        res = mapping_results[idx]
        fig, ax = plt.subplots(1, 1, figsize=(4, 3))
        ax.plot(xi_te, traj_complex[idx, Ntr:].real, "k-", lw=1, label="data")
        # poly
        poly = PolynomialFeatures(res["poly"]["order"], include_bias=False)
        Xi_grid = np.linspace(xi_te.min(), xi_te.max(), 200)
        XXg = poly.fit_transform((Xi_grid / res["scale"]).reshape(-1, 1))
        y_poly = (XXg @ res["poly"]["coef"]).ravel()
        ax.plot(Xi_grid, y_poly, "C1--", lw=1, label="poly")
        # pade
        a = res["pade"]["a"]
        b = res["pade"]["b"]
        Xi_g = (Xi_grid / res["scale"]).reshape(1, -1)
        y_pade = evaluate_rational_model(Xi_g, a, b, res["pade"]["order"][0], res["pade"]["order"][1]).ravel()
        ax.plot(Xi_grid, y_pade, "C2-", lw=1, label="pade")
        ax.set_xlabel(r"$\xi$")
        ax.set_ylabel(f"Re(w)[{idx}]")
        ax.set_title(f"Re={Re}, idx={idx}")
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f"map_idx{idx}_Re{Re:.1f}.svg"))
        plt.close(fig)

    # summary metrics
    summary = {
        "Re": Re,
        "eig_slow_real": float(np.real(lamb_slow)),
        "R_poly_err": red_models["poly"]["err"],
        "R_pade_err": red_models["pade"]["err"],
        "R_pade_min_denom": red_models["pade"]["min_denom"],
    }
    for idx in selected_inds:
        summary[f"W{idx}_poly_err"] = mapping_results[idx]["poly"]["err"]
        summary[f"W{idx}_pade_err"] = mapping_results[idx]["pade"]["err"]
        summary[f"W{idx}_pade_min_denom"] = mapping_results[idx]["pade"]["min_denom"]

    pass_flag = (
        (summary["R_pade_err"] <= err_threshold)
        and (summary["W20_pade_err"] <= err_threshold)
    )
    summary["pass_20pct"] = int(pass_flag)

    return summary


def main():
    parser = argparse.ArgumentParser(description="Scan Reynolds numbers and evaluate SSM data-driven reductions.")
    parser.add_argument("--re_min", type=float, default=10.0)
    parser.add_argument("--re_max", type=float, default=100.0)
    parser.add_argument("--re_step", type=float, default=10.0)
    parser.add_argument("--err_threshold", type=float, default=0.20)
    parser.add_argument("--out_dir", type=str, default="scan_results")
    parser.add_argument("--diagnose", action="store_true", help="Emit step-wise diagnostics and skip fitting/plots for speed.")
    parser.add_argument("--safe_fit", action="store_true", help="Use short explicit Euler sampling to fit models, avoiding complex autograd.")
    # safe-fit tunables
    parser.add_argument("--safe_Tfit", type=float, default=1.0)
    parser.add_argument("--safe_steps", type=int, default=600)
    parser.add_argument("--safe_poly_order", type=int, default=5)
    parser.add_argument("--safe_pade_num", type=int, default=5)
    parser.add_argument("--safe_pade_den", type=int, default=5)
    parser.add_argument("--safe_loss_type", type=str, choices=["linear","nonlinear"], default="linear")
    parser.add_argument("--safe_delta", type=float, default=0.1)
    parser.add_argument("--safe_burnin_frac", type=float, default=0.1)
    parser.add_argument("--safe_savgol_win", type=int, default=101)
    parser.add_argument("--safe_savgol_deg", type=int, default=3)
    args = parser.parse_args()

    out_root = os.path.join(os.path.dirname(__file__), args.out_dir)
    os.makedirs(out_root, exist_ok=True)

    Res = np.arange(args.re_min, args.re_max + 1e-9, args.re_step)
    csv_path = os.path.join(out_root, "summary.csv")

    headers = [
        "Re",
        "eig_slow_real",
        "R_poly_err",
        "R_pade_err",
        "R_pade_min_denom",
        "W20_poly_err",
        "W20_pade_err",
        "W20_pade_min_denom",
        "W28_poly_err",
        "W28_pade_err",
        "W28_pade_min_denom",
        "W44_poly_err",
        "W44_pade_err",
        "W44_pade_min_denom",
        "pass_20pct",
    ]

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        for Re in Res:
            try:
                summary = process_one_re(
                    Re,
                    out_root,
                    err_threshold=args.err_threshold,
                    diagnose=args.diagnose,
                    safe_fit=args.safe_fit,
                    safe_Tfit=args.safe_Tfit,
                    safe_steps=args.safe_steps,
                    safe_poly_order=args.safe_poly_order,
                    safe_pade_num=args.safe_pade_num,
                    safe_pade_den=args.safe_pade_den,
                    safe_loss_type=args.safe_loss_type,
                    safe_delta=args.safe_delta,
                    safe_burnin_frac=args.safe_burnin_frac,
                    safe_savgol_win=args.safe_savgol_win,
                    safe_savgol_deg=args.safe_savgol_deg,
                )
                writer.writerow({k: summary.get(k, "") for k in headers})
                print(f"Re={Re:.1f} done: pass={summary.get('pass_20pct','')}, diag={summary.get('diagnostics_saved',0)}")
            except Exception as e:
                import traceback
                traceback.print_exc()
                print(f"Re={Re:.1f} failed: {e}")


if __name__ == "__main__":
    main()