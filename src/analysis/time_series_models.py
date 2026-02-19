from typing import Dict, Tuple, Any

import numpy as np

# Model registry: define name, param names, model function, jacobian, p0 builder, bounds
MODELS: Dict[str, Dict[str, Any]] = {}

def register_model(
    name: str,
    param_names: Tuple[str, ...],
    func: Any,
    jac: Any,
    p0_builder: Any,
    bounds: Tuple[Tuple[float, ...], Tuple[float, ...]],
    loss: str = 'least_squares'
) -> None:
    """
    Register a model under `name` with:
      - param_names: tuple of parameter names
      - func(x, *params) -> y
      - jac(x, *params) -> jacobian
      - p0_builder(x, y) -> initial parameter guess tuple
      - bounds: (lower_bounds, upper_bounds)
    """
    MODELS[name] = {
        "param_names": param_names,
        "func": func,
        "jac": jac,
        "p0": p0_builder,
        "bounds": bounds,
        "loss": loss
    }

def _normalise(arr):
    "Normalizes an array of values. Useful for all models"
    mu, sigma = arr.mean(), arr.std() or 1.0
    return (arr - mu) / sigma, mu, sigma

# Original parametrization
def _model_orig(x, A, lam, gamma, t0, K):
    """
    f(x) = A * exp(-λ * (γ * x + t₀)) * log(γ * x + t₀) + K
    """
    g = gamma * x + t0
    return A * np.exp(- lam * g) * np.log(g) + K

def _jac_orig(x, A, lam, gamma, t0, K):
    """
    Jacobian of the original model:
    Returns ∂f/∂A, ∂f/∂λ, ∂f/∂γ, ∂f/∂t₀, ∂f/∂K
    """
    g = gamma * x + t0
    dF_dA = np.exp(-lam * g) * np.log(g)
    dF_dlam = -A * g * np.exp(-lam * g) * np.log(g)
    dF_dgamma = A * np.exp(-lam * g) * (-lam * np.log(g) + 1 / g) * x
    dF_dt0 = A * np.exp(-lam * g) * (-lam * np.log(g) + 1 / g)
    dF_dK = np.ones_like(x)
    return np.vstack((dF_dA, dF_dlam, dF_dgamma, dF_dt0, dF_dK)).T

def _p0_orig(x, y):
    """
    Initial parameter guess:
    A   = range of y
    λ   = inverse std of x
    γ   = inverse range of x
    t₀  = 1.0
    K   = midrange of y
    """
    A   = np.ptp(y)
    lam   = 1.0 / (x.std() or 1.0)
    gamma   = 1.0 / (np.ptp(x) or 1.0)
    t0  = 1.0
    K   = y.min() + A / 2
    return (A, lam, gamma, t0, K)

register_model(
    name="original",
    param_names=("A", "λ", "γ", "t0", "K"),
    func=_model_orig,
    jac=_jac_orig,
    p0_builder=_p0_orig,
    bounds=((
        -np.inf, 0, 0, -np.inf, -np.inf
    ), (
        np.inf, np.inf, np.inf, np.inf, np.inf
    ))
)

register_model(
    name="original_regularized",
    param_names=("A", "λ", "γ", "t0", "K"),
    func=_model_orig,
    jac=_jac_orig,
    p0_builder=_p0_orig,
    bounds=((
        -np.inf, 0, 0, -np.inf, -np.inf
    ), (
        np.inf, np.inf, np.inf, np.inf, np.inf
    )),
    loss='lsq_custom'
)

# Re-parameterized model with greek-style notation:
def _model_reparam(x, A_1, A_2, beta, tau0, K):
    """
    f(x) = exp(-β * x) * (A_1 * log(x + τ0) + A_2) + K
    """
    E = np.exp(-beta * x)
    return E * (A_1 * np.log(x + tau0) + A_2) + K

def _jac_reparam(x, A_1, A_2, beta, tau0, K):
    """
    Jacobian of the reparameterized model:
    Returns ∂f/∂A_1, ∂f/∂A_2, ∂f/∂β, ∂f/∂τ0, ∂f/∂K
    """
    E = np.exp(-beta * x)
    L = np.log(x + tau0)

    dA_1 = E * L
    dA_2 = E
    dbeta = -x * E * (A_1 * L + A_2)
    dtau0 = A_1 * E / (x + tau0)
    dK = np.ones_like(x)
    return np.vstack((dA_1, dA_2, dbeta, dtau0, dK)).T

def _p0_reparam(x, y):
    # Build initial guess based on original parametrization
    A, lam, gamma, t0, K = _p0_orig(x, y)
    
    # Reparameterization:
    # f(x) = A * exp(-λ * (γ x + t0)) * log(γ x + t0) + K
    #      = A' * exp(-β x) * log(x + τ0) + A_2 * exp(-β x) + K
    
    beta = lam * gamma                    # decay rate
    tau0 = t0 / gamma                   # horizontal shift
    A_1 = A * np.exp(-lam * t0)      # log amplitude
    A_2 = A_1 * np.log(gamma)          # pure exp amplitude
    return (A_1, A_2/100, beta, tau0/100, K)

register_model(
    name="reparam",
    param_names=("A_1", "A_2", "β", "τ0", "K"),
    func=_model_reparam,
    jac=_jac_reparam,
    p0_builder=_p0_reparam,
    bounds=((
        -np.inf, -np.inf, 0.0, -np.inf, -np.inf
    ), (
        np.inf, np.inf, np.inf, np.inf, np.inf
    ))
)

register_model(
    name="reparam_hard_bounds",
    param_names=("A_1", "A_2", "β", "τ0", "K"),
    func=_model_reparam,
    jac=_jac_reparam,
    p0_builder=_p0_reparam,
    bounds=((
        -1e+4, -1e+4, 0.0, -1e+4, -1e+4
    ), (
        1e+4, 1e+4, 1e+4, 1e+4, 1e+4
    )),
    #loss='param_cost'
)

register_model(
    name="reparam_regularized",
    param_names=("A_1", "A_2", "β", "τ0", "K"),
    func=_model_reparam,
    jac=_jac_reparam,
    p0_builder=_p0_reparam,
    bounds=((
        -np.inf, -np.inf, 0.0, -np.inf, -np.inf
    ), (
        np.inf, np.inf, np.inf, np.inf, np.inf
    )),
    loss='lsq_custom'
)

# No-decay model (B=0)
def _model_no_decay(x, a, c, d):
    return a * np.log(x + c) + d

def _jac_no_decay(x, a, c, d):
    dF_da = np.log(x + c)
    dF_dc = a / (x + c)
    dF_dd = np.ones_like(x)
    return np.vstack((dF_da, dF_dc, dF_dd)).T


def _p0_no_decay(x, y):
    a0, _, c0, d0, _ = _p0_orig(x, y)
    # B=0, so same A0, A1_0, G0, d0
    return (a0, c0, d0)

"""register_model(
    name="no_decay",
    param_names=("a", "c", "d"),
    func=_model_no_decay,
    jac=_jac_no_decay,
    p0_builder=_p0_no_decay,
    bounds=([
        -np.inf, 1e-6, -np.inf
    ], [
        np.inf, np.inf, np.inf
    ])
)"""

# -------------------------------------------------
# Generic numeric Jacobian generator
# -------------------------------------------------
def _numeric_jac(func, eps: float = 1e-6):
    """
    Returns a jacobian function for `func` via central finite differences.
    """
    def jac(x: np.ndarray, *params: float) -> np.ndarray:
        y0 = func(x, *params)
        J = []
        for i in range(len(params)):
            up = list(params)
            dn = list(params)
            up[i] += eps
            dn[i] -= eps
            y_up = func(x, *up)
            y_dn = func(x, *dn)
            deriv = (y_up - y_dn) / (2 * eps)
            J.append(deriv)
        return np.vstack(J).T
    return jac

def first_order_step_response(t: np.ndarray, K: float, tau: float) -> np.ndarray:
    r"""
    Step-1 (first-order) step response:
    \( y(t) = K \left(1 - e^{-t/\tau}\right) \)
    """
    return K * (1 - np.exp(-t / tau))


def _jac_first_order(t: np.ndarray, K: float, tau: float) -> np.ndarray:
    dK = 1 - np.exp(-t / tau)
    dtau = K * (t / tau**2) * np.exp(-t / tau)
    return np.vstack((dK, dtau)).T


def _p0_first_order(x: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    return (
        np.max(y),             # K
        0.5 * np.max(x)        # tau
    )

register_model(
    name="step1",
    param_names=("K", "tau"),
    func=first_order_step_response,
    jac=_jac_first_order,
    p0_builder=_p0_first_order,
    bounds=([0, 0], [np.inf, np.inf]),
)

# Second-order step response
def second_order_step_response(t: np.ndarray, K: float, omega_n: float, zeta: float) -> np.ndarray:
    r"""
    Step-2 (second-order) step response:
    Underdamped (0 <= zeta < 1):
    \( y(t) = K \left[1 - \frac{1}{\sqrt{1-\zeta^2}} e^{-\zeta \omega_n t}
    \sin(\omega_d t + \arccos(\zeta))\right], \ \omega_d = \omega_n \sqrt{1-\zeta^2} \)
    Critically damped (zeta = 1):
    \( y(t) = K \left[1 - e^{-\omega_n t}(1+\omega_n t)\right] \)
    Overdamped (zeta > 1):
    \( y(t) = K \left[1 - \left(\frac{r_2}{r_2-r_1} e^{r_1 t} + \frac{r_1}{r_1-r_2} e^{r_2 t}\right)\right] \),
    \( r_{1,2} = -\omega_n\left(\zeta \mp \sqrt{\zeta^2-1}\right) \)
    """
    # Underdamped
    if zeta < 1:
        omega_d = omega_n * np.sqrt(1 - zeta**2)
        return K * (1 - (1 / np.sqrt(1 - zeta**2)) * np.exp(-zeta * omega_n * t)
                    * np.sin(omega_d * t + np.arccos(zeta)))
    # Critically damped
    elif np.isclose(zeta, 1.0):
        return K * (1 - np.exp(-omega_n * t) * (1 + omega_n * t))
    # Overdamped
    else:
        r1 = -omega_n * (zeta - np.sqrt(zeta**2 - 1))
        r2 = -omega_n * (zeta + np.sqrt(zeta**2 - 1))
        return K * (1 - (np.exp(r1 * t) * (r2 / (r2 - r1)) + np.exp(r2 * t) * (r1 / (r1 - r2))))

_jac_second_order = _numeric_jac(second_order_step_response)

def _p0_second_order(x: np.ndarray, y: np.ndarray) -> Tuple[float, float, float]:
    # initialize from first-order fit
    K0, tau0 = _p0_first_order(x, y)
    return (
        K0,             # K
        1.0 / tau0,     # omega_n
        0.5             # zeta
    )

register_model(
    name="step2",
    param_names=("K", "omega_n", "zeta"),
    func=second_order_step_response,
    jac=_jac_second_order,
    p0_builder=_p0_second_order,
    bounds=((0, 0, 0), (np.inf, np.inf, 2.0)),
)
