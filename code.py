import time
import numpy as np


def estimate_lipschitz(X: np.ndarray, lam: float, n_iters: int = 30) -> float:
    """Computes L = sigma_max(X)^2 / (2n) + lam via power iteration."""
    n, d = X.shape
    rng = np.random.default_rng(0)
    v = rng.normal(size=d)
    v /= np.linalg.norm(v)
    for _ in range(n_iters):
        u = X @ v
        v = X.T @ u
        v /= np.linalg.norm(v)
    sigma_max_sq = float(np.sum((X @ v) ** 2))
    return sigma_max_sq / (2.0 * n) + lam


def softmax_loss_and_grad(
    W: np.ndarray, X: np.ndarray, Y: np.ndarray, lam: float
) -> tuple[float, np.ndarray]:
    """Numerically stable multinomial cross-entropy + L2 regularization."""
    n = X.shape[0]
    logits = X @ W
    max_logits = np.max(logits, axis=1, keepdims=True)
    shifted = logits - max_logits
    log_sum_exp = max_logits + np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))

    nll = -np.sum(Y * (logits - log_sum_exp)) / n
    reg = 0.5 * lam * np.sum(W * W)
    P = np.exp(logits - log_sum_exp)
    grad = (X.T @ (P - Y)) / n + lam * W
    return float(nll + reg), grad


def fit_softmax_gd(
    X: np.ndarray, Y: np.ndarray, lam: float, n_epochs: int = 100
) -> dict:
    L = estimate_lipschitz(X, lam)
    lr = 1.0 / L
    W = np.zeros((X.shape[1], Y.shape[1]))
    history = {"epoch": [], "loss": [], "time": []}

    t0 = time.perf_counter()
    for ep in range(n_epochs):
        loss, grad = softmax_loss_and_grad(W, X, Y, lam)
        history["epoch"].append(ep)
        history["loss"].append(loss)
        history["time"].append(time.perf_counter() - t0)
        W -= lr * grad
    return {"W": W, "history": history}


def fit_softmax_nesterov(
    X: np.ndarray, Y: np.ndarray, lam: float, n_epochs: int = 100
) -> dict:
    L = estimate_lipschitz(X, lam)
    lr = 1.0 / L
    sqrt_kappa = np.sqrt(L / lam)
    beta = (sqrt_kappa - 1.0) / (sqrt_kappa + 1.0)

    W = np.zeros((X.shape[1], Y.shape[1]))
    Z = W.copy()
    history = {"epoch": [], "loss": [], "time": []}

    t0 = time.perf_counter()
    for ep in range(n_epochs):
        loss, _ = softmax_loss_and_grad(W, X, Y, lam)
        history["epoch"].append(ep)
        history["loss"].append(loss)
        history["time"].append(time.perf_counter() - t0)

        _, grad_Z = softmax_loss_and_grad(Z, X, Y, lam)
        W_next = Z - lr * grad_Z
        Z = W_next + beta * (W_next - W)
        W = W_next
    return {"W": W, "history": history}


def fit_softmax_sgd(
    X: np.ndarray,
    Y: np.ndarray,
    lam: float,
    batch_size: int = 128,
    lr0: float = 0.2,
    decay: float = 0.05,
    n_epochs: int = 100,
    seed: int = 42,
) -> dict:
    rng = np.random.default_rng(seed)
    n, d = X.shape
    K = Y.shape[1]
    W = np.zeros((d, K))
    history = {"epoch": [], "loss": [], "time": []}

    t0 = time.perf_counter()
    for ep in range(n_epochs):
        loss, _ = softmax_loss_and_grad(W, X, Y, lam)
        history["epoch"].append(ep)
        history["loss"].append(loss)
        history["time"].append(time.perf_counter() - t0)

        lr = lr0 / (1.0 + decay * ep)
        perm = rng.permutation(n)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            _, grad = softmax_loss_and_grad(W, X[idx], Y[idx], lam)
            W -= lr * grad
    return {"W": W, "history": history}


def fit_binary_linear_svm_dcd(
    X: np.ndarray,
    y_bin: np.ndarray,
    C: float = 1.0,
    max_iter: int = 100,
    tol: float = 1e-4,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Solves binary L1-hinge linear SVM via Dual Coordinate Descent."""
    rng = np.random.default_rng(seed)
    n, d = X.shape
    alpha = np.zeros(n, dtype=np.float64)
    w = np.zeros(d, dtype=np.float64)
    Q_diag = np.sum(X * X, axis=1)  # Q_ii = ||x_i||^2

    for _ in range(max_iter):
        pg_max = -np.inf
        pg_min = np.inf
        for i in rng.permutation(n):
            if Q_diag[i] == 0.0:
                continue

            G = y_bin[i] * np.dot(w, X[i]) - 1.0

            # Projected gradient onto [0, C]
            if alpha[i] == 0.0:
                pg = min(G, 0.0)
            elif alpha[i] == C:
                pg = max(G, 0.0)
            else:
                pg = G

            pg_max = max(pg_max, pg)
            pg_min = min(pg_min, pg)

            if abs(pg) > 1e-12:
                alpha_old = alpha[i]
                alpha[i] = np.clip(alpha_old - G / Q_diag[i], 0.0, C)
                delta = alpha[i] - alpha_old
                if delta != 0.0:
                    w += delta * y_bin[i] * X[i]

        if pg_max - pg_min <= tol:
            break

    return w, alpha


class OneVsRestLinearSVM:
    """One-vs-Rest multiclass wrapper around Dual Coordinate Descent Linear SVM."""

    def __init__(
        self, C: float = 1.0, max_iter: int = 100, tol: float = 1e-4, fit_intercept: bool = True
    ):
        self.C = C
        self.max_iter = max_iter
        self.tol = tol
        self.fit_intercept = fit_intercept

    def _augment(self, X: np.ndarray) -> np.ndarray:
        if self.fit_intercept:
            return np.hstack([X, np.ones((X.shape[0], 1), dtype=X.dtype)])
        return X

    def fit(self, X: np.ndarray, y: np.ndarray) -> "OneVsRestLinearSVM":
        X_aug = self._augment(X)
        self.classes_ = np.unique(y)
        K = len(self.classes_)
        self.W_ = np.zeros((X_aug.shape[1], K), dtype=np.float64)

        for k, cls in enumerate(self.classes_):
            y_bin = np.where(y == cls, 1.0, -1.0)
            w_k, _ = fit_binary_linear_svm_dcd(
                X_aug, y_bin, C=self.C, max_iter=self.max_iter, tol=self.tol, seed=42 + k
            )
            self.W_[:, k] = w_k
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        return self._augment(X) @ self.W_

    def predict(self, X: np.ndarray) -> np.ndarray:
        scores = self.decision_function(X)
        return self.classes_[np.argmax(scores, axis=1)]
