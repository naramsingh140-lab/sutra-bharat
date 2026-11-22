"""Native Hinglish Classic ML & Statistics Library ('ankganit') for Sutra v6.0."""

from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from .ai_engine import Tensor


def _to_arr(data: Any) -> np.ndarray:
    arr = data.data if isinstance(data, Tensor) else np.array(data, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("Khali data par ganana nahi ho sakti.")
    return arr


def ausat(data: Any) -> float:
    return float(np.mean(_to_arr(data)))


def madhyika(data: Any) -> float:
    return float(np.median(_to_arr(data)))


def bikhrao(data: Any) -> float:
    return float(np.std(_to_arr(data)))


def sambandh(x: Any, y: Any) -> float:
    ax = _to_arr(x).reshape(-1)
    ay = _to_arr(y).reshape(-1)
    if ax.shape[0] != ay.shape[0] or ax.shape[0] < 2:
        raise ValueError("sambandh() ke liye barabar lambai (>= 2) chahiye.")
    if np.std(ax) == 0 or np.std(ay) == 0:
        return 0.0
    return float(np.corrcoef(ax, ay)[0, 1])


class KNNClassifier:
    """K-Nearest Neighbors classifier written natively in NumPy."""

    def __init__(self, k: int = 3):
        if int(k) <= 0:
            raise ValueError("k must be > 0")
        self.k = int(k)
        self.X_train: Optional[np.ndarray] = None
        self.y_train: Optional[np.ndarray] = None

    def sikhao(self, X: Any, y: Any) -> "KNNClassifier":
        X_arr = _to_arr(X)
        y_arr = _to_arr(y).reshape(-1)
        if X_arr.shape[0] != y_arr.shape[0]:
            raise ValueError("X aur y ki row sankhya barabar honi chahiye.")
        self.X_train = X_arr
        self.y_train = y_arr
        return self

    def andaaza(self, X: Any) -> List[int]:
        if self.X_train is None:
            raise ValueError("Pehle sikhao() se model train karein.")
        X_q = _to_arr(X)
        if X_q.ndim == 1:
            X_q = X_q[None, :]
        if X_q.shape[1] != self.X_train.shape[1]:
            raise ValueError(f'KNNClassifier ko {self.X_train.shape[1]} features chahiye, aapne {X_q.shape[1]} diye.')
        preds = []
        k_eff = min(self.k, self.X_train.shape[0])
        for row in X_q:
            dists = np.linalg.norm(self.X_train - row, axis=1)
            nn_idx = np.argsort(dists)[:k_eff]
            labels, counts = np.unique(self.y_train[nn_idx], return_counts=True)
            preds.append(int(labels[np.argmax(counts)]))
        return preds


class KMeans:
    """K-Means Clustering written natively in NumPy."""

    def __init__(self, clusters: int = 2, max_iter: int = 100, seed: int = 42):
        if int(clusters) <= 0:
            raise ValueError("clusters must be > 0")
        self.k = int(clusters)
        self.max_iter = int(max_iter)
        self.seed = int(seed)
        self.centers: Optional[np.ndarray] = None

    def sikhao(self, X: Any) -> "KMeans":
        X_arr = _to_arr(X)
        if X_arr.shape[0] < self.k:
            raise ValueError(f"Kam se kam {self.k} rows chahiye.")
        rng = np.random.default_rng(self.seed)
        init_idx = rng.choice(X_arr.shape[0], size=self.k, replace=False)
        centers = X_arr[init_idx].copy()
        for _ in range(self.max_iter):
            dists = np.linalg.norm(X_arr[:, None, :] - centers[None, :, :], axis=2)
            labels = np.argmin(dists, axis=1)
            new_centers = np.array([
                X_arr[labels == j].mean(axis=0) if np.any(labels == j) else centers[j]
                for j in range(self.k)
            ])
            if np.allclose(centers, new_centers):
                break
            centers = new_centers
        self.centers = centers
        return self

    def andaaza(self, X: Any) -> List[int]:
        if self.centers is None:
            raise ValueError("Pehle sikhao() chalayein.")
        X_q = _to_arr(X)
        if X_q.ndim == 1:
            X_q = X_q[None, :]
        if X_q.shape[1] != self.centers.shape[1]:
            raise ValueError(f'KMeans ko {self.centers.shape[1]} features chahiye, aapne {X_q.shape[1]} diye.')
        dists = np.linalg.norm(X_q[:, None, :] - self.centers[None, :, :], axis=2)
        return [int(c) for c in np.argmin(dists, axis=1)]


class DecisionTree:
    """Gini-impurity Decision Tree Classifier written natively in NumPy."""

    def __init__(self, max_depth: int = 4):
        if int(max_depth) <= 0:
            raise ValueError("max_depth must be > 0")
        self.max_depth = int(max_depth)
        self.tree: Optional[Dict[str, Any]] = None

    def _gini(self, y: np.ndarray) -> float:
        if y.size == 0:
            return 0.0
        _, counts = np.unique(y, return_counts=True)
        probs = counts / y.size
        return float(1.0 - np.sum(probs ** 2))

    def _build(self, X: np.ndarray, y: np.ndarray, depth: int) -> Dict[str, Any]:
        labels, counts = np.unique(y, return_counts=True)
        majority = int(labels[np.argmax(counts)])
        if depth >= self.max_depth or labels.size == 1 or X.shape[0] < 2:
            return {"leaf": True, "label": majority}
        best_gini, best_feat, best_thr = 1.0, None, None
        n, m = X.shape
        for f in range(m):
            vals = np.unique(X[:, f])
            for thr in vals:
                left_mask = X[:, f] <= thr
                right_mask = ~left_mask
                if not np.any(left_mask) or not np.any(right_mask):
                    continue
                g = (np.sum(left_mask) / n) * self._gini(y[left_mask]) + (np.sum(right_mask) / n) * self._gini(y[right_mask])
                if g < best_gini:
                    best_gini, best_feat, best_thr = g, f, float(thr)
        if best_feat is None:
            return {"leaf": True, "label": majority}
        lm = X[:, best_feat] <= best_thr
        return {
            "leaf": False, "feat": best_feat, "thr": best_thr,
            "left": self._build(X[lm], y[lm], depth + 1),
            "right": self._build(X[~lm], y[~lm], depth + 1),
        }

    def sikhao(self, X: Any, y: Any) -> "DecisionTree":
        X_arr = _to_arr(X)
        y_arr = _to_arr(y).reshape(-1)
        if X_arr.shape[0] != y_arr.shape[0]:
            raise ValueError("X aur y ki row sankhya barabar honi chahiye.")
        self.n_features = X_arr.shape[1]
        self.tree = self._build(X_arr, y_arr, 0)
        return self

    def _pred_one(self, row: np.ndarray, node: Dict[str, Any]) -> int:
        if node["leaf"]:
            return int(node["label"])
        branch = node["left"] if row[node["feat"]] <= node["thr"] else node["right"]
        return self._pred_one(row, branch)

    def andaaza(self, X: Any) -> List[int]:
        if self.tree is None:
            raise ValueError("Pehle sikhao() se tree train karein.")
        X_q = _to_arr(X)
        if X_q.ndim == 1:
            X_q = X_q[None, :]
        if X_q.shape[1] != self.n_features:
            raise ValueError(f'DecisionTree ko {self.n_features} features chahiye, aapne {X_q.shape[1]} diye.')
        return [self._pred_one(r, self.tree) for r in X_q]
