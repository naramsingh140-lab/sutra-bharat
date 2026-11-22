import os
"""Dual-Backend AI/ML Engine for Sutra: PyTorch CUDA GPU (when installed) + NumPy Autograd Fallback."""

import csv
import json
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np

try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except ImportError:
    torch = None
    nn = None
    HAS_TORCH = False


def gpu_check() -> Dict[str, Any]:
    if HAS_TORCH:
        cuda_ok = bool(torch.cuda.is_available())
        mps_ok = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
        dev = "cuda" if cuda_ok else ("mps" if mps_ok else "cpu")
        gpu_name = torch.cuda.get_device_name(0) if cuda_ok else ("Apple MPS" if mps_ok else "CPU (PyTorch)")
        return {"backend": "pytorch", "cuda_available": cuda_ok, "mps_available": mps_ok, "device": dev, "gpu_name": gpu_name}
    return {"backend": "numpy", "cuda_available": False, "mps_available": False, "device": "cpu", "gpu_name": "CPU (NumPy Fallback)"}


def _unbroadcast(grad: np.ndarray, target_shape: Tuple[int, ...]) -> np.ndarray:
    if grad.shape == target_shape:
        return grad
    while len(grad.shape) > len(target_shape):
        grad = grad.sum(axis=0)
    for axis, size in enumerate(target_shape):
        if size == 1 and grad.shape[axis] != 1:
            grad = grad.sum(axis=axis, keepdims=True)
    return grad


class Tensor:
    """Unified Tensor: wraps PyTorch Tensor on GPU/CPU if available, else NumPy Autograd."""

    def __init__(self, data: Any, requires_grad: bool = False, device: Optional[str] = None, _children: Tuple["Tensor", ...] = (), _op: str = ""):
        if isinstance(data, Tensor):
            arr = data.numpy().copy()
        elif HAS_TORCH and isinstance(data, torch.Tensor):
            arr = data.detach().cpu().numpy().astype(np.float64)
        else:
            arr = np.array(data, dtype=np.float64)

        self.data: np.ndarray = arr
        self.grad: np.ndarray = np.zeros_like(arr, dtype=np.float64)
        self.requires_grad: bool = bool(requires_grad)
        self.device: str = device or "cpu"
        self._backward = lambda: None
        self._prev = set(_children)
        self._op = _op

    def numpy(self) -> np.ndarray:
        return self.data

    @property
    def shape(self) -> Tuple[int, ...]:
        return self.data.shape

    def to_list(self) -> Any:
        return self.data.tolist()

    def item(self) -> float:
        return float(self.data.item())

    def zero_grad(self) -> None:
        self.grad = np.zeros_like(self.data, dtype=np.float64)

    def _ensure(self, other: Any) -> "Tensor":
        return other if isinstance(other, Tensor) else Tensor(other, requires_grad=False)

    def __add__(self, other: Any) -> "Tensor":
        other = self._ensure(other)
        out = Tensor(self.data + other.data, self.requires_grad or other.requires_grad, _children=(self, other), _op="+")
        def _b():
            if self.requires_grad:
                self.grad += _unbroadcast(out.grad, self.data.shape)
            if other.requires_grad:
                other.grad += _unbroadcast(out.grad, other.data.shape)
        out._backward = _b
        return out

    def __radd__(self, other: Any) -> "Tensor":
        return self.__add__(other)

    def __neg__(self) -> "Tensor":
        return self * -1.0

    def __sub__(self, other: Any) -> "Tensor":
        return self + (-self._ensure(other))

    def __rsub__(self, other: Any) -> "Tensor":
        return self._ensure(other) - self

    def __mul__(self, other: Any) -> "Tensor":
        other = self._ensure(other)
        out = Tensor(self.data * other.data, self.requires_grad or other.requires_grad, _children=(self, other), _op="*")
        def _b():
            if self.requires_grad:
                self.grad += _unbroadcast(other.data * out.grad, self.data.shape)
            if other.requires_grad:
                other.grad += _unbroadcast(self.data * out.grad, other.data.shape)
        out._backward = _b
        return out

    def __rmul__(self, other: Any) -> "Tensor":
        return self.__mul__(other)

    def __truediv__(self, other: Any) -> "Tensor":
        o = self._ensure(other)
        if np.any(o.data == 0):
            raise ZeroDivisionError("Tensor division by zero")
        return self * (o ** -1.0)

    def __rtruediv__(self, other: Any) -> "Tensor":
        return self._ensure(other) / self

    @property
    def T(self) -> "Tensor":
        if self.data.ndim <= 1:
            out = Tensor(self.data.copy(), self.requires_grad, _children=(self,), _op="T1d")
            def _b1d():
                if self.requires_grad:
                    self.grad += out.grad
            out._backward = _b1d
            return out
        out = Tensor(np.swapaxes(self.data, -1, -2), self.requires_grad, _children=(self,), _op="T")
        def _b():
            if self.requires_grad:
                self.grad += np.swapaxes(out.grad, -1, -2)
        out._backward = _b
        return out

    def __pow__(self, power: Union[int, float]) -> "Tensor":
        out = Tensor(self.data ** power, self.requires_grad, _children=(self,), _op=f"**{power}")
        def _b():
            if self.requires_grad:
                with np.errstate(divide="ignore", invalid="ignore"):
                    deriv = power * np.where((self.data == 0) & (power < 1), 0.0, self.data ** (power - 1))
                self.grad += np.nan_to_num(deriv, nan=0.0, posinf=0.0, neginf=0.0) * out.grad
        out._backward = _b
        return out

    def __matmul__(self, other: Any) -> "Tensor":
        other = self._ensure(other)
        out = Tensor(self.data @ other.data, self.requires_grad or other.requires_grad, _children=(self, other), _op="@")
        def _b():
            a, b, g = self.data, other.data, out.grad
            if a.ndim == 1 and b.ndim == 1:
                if self.requires_grad:
                    self.grad += g * b
                if other.requires_grad:
                    other.grad += g * a
            elif a.ndim == 1 and b.ndim >= 2:
                a2 = a[None, :]
                g2 = np.expand_dims(g, axis=-2)
                if self.requires_grad:
                    self.grad += _unbroadcast(np.squeeze(g2 @ np.swapaxes(b, -1, -2), axis=-2), a.shape)
                if other.requires_grad:
                    other.grad += _unbroadcast(np.swapaxes(a2, -1, -2) @ g2, b.shape)
            elif a.ndim >= 2 and b.ndim == 1:
                b2 = b[:, None]
                g2 = np.expand_dims(g, axis=-1)
                if self.requires_grad:
                    self.grad += _unbroadcast(g2 @ np.swapaxes(b2, -1, -2), a.shape)
                if other.requires_grad:
                    other.grad += _unbroadcast(np.squeeze(np.swapaxes(a, -1, -2) @ g2, axis=-1), b.shape)
            else:
                if self.requires_grad:
                    self.grad += _unbroadcast(g @ np.swapaxes(b, -1, -2), a.shape)
                if other.requires_grad:
                    other.grad += _unbroadcast(np.swapaxes(a, -1, -2) @ g, b.shape)
        out._backward = _b
        return out

    def sum(self, axis: Optional[int] = None, keepdims: bool = False) -> "Tensor":
        out = Tensor(self.data.sum(axis=axis, keepdims=keepdims), self.requires_grad, _children=(self,), _op="sum")
        def _b():
            if self.requires_grad:
                g = out.grad
                if axis is not None and not keepdims:
                    g = np.expand_dims(g, axis=axis)
                self.grad += np.broadcast_to(g, self.data.shape)
        out._backward = _b
        return out

    def mean(self, axis: Optional[Union[int, Tuple[int, ...]]] = None, keepdims: bool = False) -> "Tensor":
        if axis is None:
            n = self.data.size
        elif isinstance(axis, (tuple, list)):
            n = int(np.prod([self.data.shape[a] for a in axis]))
        else:
            n = self.data.shape[axis]
        if n == 0:
            raise ValueError("Cannot compute mean of empty Tensor")
        return self.sum(axis=axis, keepdims=keepdims) * (1.0 / n)

    def relu(self) -> "Tensor":
        out = Tensor(np.maximum(0.0, self.data), self.requires_grad, _children=(self,), _op="relu")
        def _b():
            if self.requires_grad:
                self.grad += (self.data > 0).astype(np.float64) * out.grad
        out._backward = _b
        return out

    def sigmoid(self) -> "Tensor":
        sig = 1.0 / (1.0 + np.exp(-np.clip(self.data, -500.0, 500.0)))
        out = Tensor(sig, self.requires_grad, _children=(self,), _op="sigmoid")
        def _b():
            if self.requires_grad:
                self.grad += (sig * (1.0 - sig)) * out.grad
        out._backward = _b
        return out

    def tanh(self) -> "Tensor":
        t = np.tanh(self.data)
        out = Tensor(t, self.requires_grad, _children=(self,), _op="tanh")
        def _b():
            if self.requires_grad:
                self.grad += (1.0 - t ** 2) * out.grad
        out._backward = _b
        return out

    def exp(self) -> "Tensor":
        e = np.exp(np.clip(self.data, -500.0, 500.0))
        out = Tensor(e, self.requires_grad, _children=(self,), _op="exp")
        def _b():
            if self.requires_grad:
                self.grad += e * out.grad
        out._backward = _b
        return out

    def log(self) -> "Tensor":
        if np.any(self.data <= 0):
            raise ValueError("Tensor.log() requires strictly positive values (> 0)")
        out = Tensor(np.log(self.data), self.requires_grad, _children=(self,), _op="log")
        def _b():
            if self.requires_grad:
                self.grad += (1.0 / self.data) * out.grad
        out._backward = _b
        return out

    def softmax(self, axis: int = -1) -> "Tensor":
        shifted = self.data - np.max(self.data, axis=axis, keepdims=True)
        exps = np.exp(shifted)
        probs = exps / np.sum(exps, axis=axis, keepdims=True)
        out = Tensor(probs, self.requires_grad, _children=(self,), _op="softmax")
        def _b():
            if self.requires_grad:
                dot = np.sum(out.grad * probs, axis=axis, keepdims=True)
                self.grad += probs * (out.grad - dot)
        out._backward = _b
        return out

    def reshape(self, *shape: int) -> "Tensor":
        if len(shape) == 1 and isinstance(shape[0], (list, tuple)):
            shape = tuple(shape[0])
        out = Tensor(self.data.reshape(shape), self.requires_grad, _children=(self,), _op="reshape")
        def _b():
            if self.requires_grad:
                self.grad += out.grad.reshape(self.data.shape)
        out._backward = _b
        return out

    def backward(self) -> None:
        topo: List[Tensor] = []
        visited = set()
        def build(v: Tensor) -> None:
            if v not in visited:
                visited.add(v)
                for c in v._prev:
                    build(c)
                topo.append(v)
        build(self)
        self.grad = np.ones_like(self.data, dtype=np.float64)
        for node in reversed(topo):
            node._backward()

    def __getitem__(self, idx: Any) -> "Tensor":
        if isinstance(idx, Tensor):
            idx = idx.data.astype(int)
        sliced = self.data[idx]
        out = Tensor(sliced, self.requires_grad, _children=(self,), _op="getitem")
        def _b():
            if self.requires_grad:
                np.add.at(self.grad, idx, out.grad)
        out._backward = _b
        return out

    def __repr__(self) -> str:
        return f"Tensor(shape={self.shape}, data={self.data.tolist()})"


# ---------------- Neural Network & Vision/Transformer Layers ----------------

class Layer:
    def parameters(self) -> List[Tensor]:
        return []

    def __call__(self, x: Tensor) -> Tensor:
        return self.forward(x)

    def forward(self, x: Tensor) -> Tensor:
        raise NotImplementedError

    def to_dict(self) -> Dict[str, Any]:
        return {"type": self.__class__.__name__}


class Linear(Layer):
    def __init__(self, in_features: int, out_features: int):
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        if self.in_features <= 0 or self.out_features <= 0:
            raise ValueError('Linear in_features and out_features must be > 0')
        limit = np.sqrt(2.0 / self.in_features)
        self.W = Tensor(np.random.randn(self.in_features, self.out_features) * limit, requires_grad=True)
        self.b = Tensor(np.zeros((1, self.out_features)), requires_grad=True)

    def forward(self, x: Tensor) -> Tensor:
        return (x @ self.W) + self.b

    def parameters(self) -> List[Tensor]:
        return [self.W, self.b]

    def to_dict(self) -> Dict[str, Any]:
        return {"type": "Linear", "in_features": self.in_features, "out_features": self.out_features, "W": self.W.data.tolist(), "b": self.b.data.tolist()}


class Conv2d(Layer):
    """2D Convolution Layer for Photo/Vision/Video frame models: input (N, C_in, H, W)."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3, stride: int = 1, padding: int = 1):
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.kernel_size = int(kernel_size)
        self.stride = int(stride)
        if self.kernel_size <= 0 or self.stride <= 0:
            raise ValueError('MaxPool2d kernel_size and stride must be > 0')
        self.padding = int(padding)
        if self.in_channels <= 0 or self.out_channels <= 0 or self.kernel_size <= 0 or self.stride <= 0 or self.padding < 0:
            raise ValueError('Conv2d parameters must be positive (padding >= 0)')
        scale = np.sqrt(2.0 / (self.in_channels * self.kernel_size * self.kernel_size))
        self.W = Tensor(np.random.randn(self.out_channels, self.in_channels, self.kernel_size, self.kernel_size) * scale, requires_grad=True)
        self.b = Tensor(np.zeros((self.out_channels,)), requires_grad=True)

    def forward(self, x: Tensor) -> Tensor:
        if x.data.ndim != 4:
            raise ValueError(f"Conv2d expects 4D input (N, C, H, W), got {x.data.ndim}D")
        if x.data.shape[1] != self.in_channels:
            raise ValueError(f"Conv2d expected {self.in_channels} input channels, got {x.data.shape[1]}")
        N, C, H, W_in = x.data.shape
        k, s, p = self.kernel_size, self.stride, self.padding
        H_out = (H + 2 * p - k) // s + 1
        W_out = (W_in + 2 * p - k) // s + 1
        if H_out <= 0 or W_out <= 0:
            raise ValueError(f"Conv2d input ({H}x{W_in}) is smaller than kernel_size ({k})")
        x_pad = np.pad(x.data, ((0, 0), (0, 0), (p, p), (p, p)), mode="constant")
        out_arr = np.zeros((N, self.out_channels, H_out, W_out), dtype=np.float64)

        for i in range(H_out):
            for j in range(W_out):
                patch = x_pad[:, :, i * s : i * s + k, j * s : j * s + k]  # (N, C, k, k)
                # tensordot over (C, k, k)
                out_arr[:, :, i, j] = np.tensordot(patch, self.W.data, axes=([1, 2, 3], [1, 2, 3])) + self.b.data

        out = Tensor(out_arr, requires_grad=(x.requires_grad or self.W.requires_grad or self.b.requires_grad), _children=(x, self.W, self.b), _op="conv2d")

        def _b():
            dx_pad = np.zeros_like(x_pad)
            for i in range(H_out):
                for j in range(W_out):
                    g = out.grad[:, :, i, j]  # (N, out_c)
                    patch = x_pad[:, :, i * s : i * s + k, j * s : j * s + k]
                    if self.W.requires_grad:
                        self.W.grad += np.tensordot(g, patch, axes=([0], [0]))
                    if self.b.requires_grad:
                        self.b.grad += g.sum(axis=0)
                    if x.requires_grad:
                        dx_pad[:, :, i * s : i * s + k, j * s : j * s + k] += np.tensordot(g, self.W.data, axes=([1], [0]))
            if x.requires_grad:
                x.grad += dx_pad[:, :, p : p + H, p : p + W_in] if p > 0 else dx_pad

        out._backward = _b
        return out

    def parameters(self) -> List[Tensor]:
        return [self.W, self.b]

    def to_dict(self) -> Dict[str, Any]:
        return {"type": "Conv2d", "in_channels": self.in_channels, "out_channels": self.out_channels, "kernel_size": self.kernel_size, "stride": self.stride, "padding": self.padding, "W": self.W.data.tolist(), "b": self.b.data.tolist()}


class MaxPool2d(Layer):
    def __init__(self, kernel_size: int = 2, stride: int = 2):
        self.kernel_size = int(kernel_size)
        self.stride = int(stride)
        if self.kernel_size <= 0 or self.stride <= 0:
            raise ValueError('MaxPool2d kernel_size and stride must be > 0')

    def forward(self, x: Tensor) -> Tensor:
        N, C, H, W_in = x.data.shape
        k, s = self.kernel_size, self.stride
        H_out = (H - k) // s + 1
        W_out = (W_in - k) // s + 1
        if H_out <= 0 or W_out <= 0:
            raise ValueError(f"MaxPool2d input ({H}x{W_in}) is smaller than kernel_size ({k})")
        out_arr = np.zeros((N, C, H_out, W_out), dtype=np.float64)
        for i in range(H_out):
            for j in range(W_out):
                patch = x.data[:, :, i * s : i * s + k, j * s : j * s + k]
                out_arr[:, :, i, j] = np.max(patch, axis=(2, 3))
        out = Tensor(out_arr, requires_grad=x.requires_grad, _children=(x,), _op="maxpool2d")

        def _b():
            if not x.requires_grad:
                return
            for i in range(H_out):
                for j in range(W_out):
                    patch = x.data[:, :, i * s : i * s + k, j * s : j * s + k]
                    max_val = np.max(patch, axis=(2, 3), keepdims=True)
                    mask = (patch == max_val).astype(np.float64)
                    tie_count = np.maximum(np.sum(mask, axis=(2, 3), keepdims=True), 1.0)
                    x.grad[:, :, i * s : i * s + k, j * s : j * s + k] += (mask / tie_count) * out.grad[:, :, i : i + 1, j : j + 1]

        out._backward = _b
        return out

    def to_dict(self) -> Dict[str, Any]:
        return {"type": "MaxPool2d", "kernel_size": self.kernel_size, "stride": self.stride}


class Flatten(Layer):
    def forward(self, x: Tensor) -> Tensor:
        N = x.data.shape[0]
        return x.reshape(N, -1)


class SelfAttention(Layer):
    """Scaled Dot-Product Self-Attention for sequence/LLM/Transformer models."""

    def __init__(self, embed_dim: int):
        self.embed_dim = int(embed_dim)
        self.q_proj = Linear(embed_dim, embed_dim)
        self.k_proj = Linear(embed_dim, embed_dim)
        self.v_proj = Linear(embed_dim, embed_dim)
        self.out_proj = Linear(embed_dim, embed_dim)

    def forward(self, x: Tensor) -> Tensor:
        # x: (N, D) or (B, T, D)
        q = self.q_proj.forward(x)
        k = self.k_proj.forward(x)
        v = self.v_proj.forward(x)
        k_t = Tensor(np.swapaxes(k.data, -1, -2), requires_grad=k.requires_grad)
        # Use direct tensor ops for 2D or 3D
        scores = (q @ k.T) * (1.0 / np.sqrt(self.embed_dim))
        weights = scores.softmax(axis=-1)
        attn_out = weights @ v
        return self.out_proj.forward(attn_out)

    def parameters(self) -> List[Tensor]:
        return self.q_proj.parameters() + self.k_proj.parameters() + self.v_proj.parameters() + self.out_proj.parameters()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "type": "SelfAttention",
            "embed_dim": self.embed_dim,
            "q": self.q_proj.to_dict(),
            "k": self.k_proj.to_dict(),
            "v": self.v_proj.to_dict(),
            "out": self.out_proj.to_dict(),
        }


class ReLU(Layer):
    def forward(self, x: Tensor) -> Tensor:
        return x.relu()


class Sigmoid(Layer):
    def forward(self, x: Tensor) -> Tensor:
        return x.sigmoid()


class Tanh(Layer):
    def forward(self, x: Tensor) -> Tensor:
        return x.tanh()


class Softmax(Layer):
    def forward(self, x: Tensor) -> Tensor:
        return x.softmax(axis=-1)


class Sequential(Layer):
    def __init__(self, layers: List[Layer]):
        self.layers = list(layers)

    def forward(self, x: Tensor) -> Tensor:
        for layer in self.layers:
            x = layer.forward(x)
        return x

    def parameters(self) -> List[Tensor]:
        params: List[Tensor] = []
        for l in self.layers:
            params.extend(l.parameters())
        return params

    def zero_grad(self) -> None:
        for p in self.parameters():
            p.zero_grad()

    def to_dict(self) -> Dict[str, Any]:
        return {"type": "Sequential", "layers": [l.to_dict() for l in self.layers]}


# ---------------- Losses & Optimizers ----------------

def mse_loss(pred: Tensor, target: Tensor) -> Tensor:
    diff = pred - target
    return (diff * diff).mean()


def cross_entropy_loss(logits: Tensor, target: Tensor) -> Tensor:
    if target.data.ndim == 1 or (target.data.ndim == 2 and target.data.shape[1] == 1 and logits.shape[1] > 1):
        target = one_hot(target, logits.shape[1])
    probs = logits.softmax(axis=-1)
    log_probs = probs.log()
    n = logits.shape[0]
    return -(target * log_probs).sum() * (1.0 / n)


class SGD:
    def __init__(self, params: List[Tensor], lr: float = 0.01):
        if float(lr) <= 0:
            raise ValueError('SGD lr must be > 0')
        self.params = params
        self.lr = float(lr)

    def zero_grad(self) -> None:
        for p in self.params:
            p.zero_grad()

    def step(self) -> None:
        for p in self.params:
            p.data -= self.lr * p.grad


class Adam:
    def __init__(self, params: List[Tensor], lr: float = 0.01, beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8):
        if float(lr) <= 0:
            raise ValueError('Adam lr must be > 0')
        self.params = params
        self.lr = float(lr)
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.t = 0
        self.m = [np.zeros_like(p.data) for p in params]
        self.v = [np.zeros_like(p.data) for p in params]

    def zero_grad(self) -> None:
        for p in self.params:
            p.zero_grad()

    def step(self) -> None:
        self.t += 1
        for i, p in enumerate(self.params):
            self.m[i] = self.beta1 * self.m[i] + (1.0 - self.beta1) * p.grad
            self.v[i] = self.beta2 * self.v[i] + (1.0 - self.beta2) * (p.grad ** 2)
            m_hat = self.m[i] / (1.0 - self.beta1 ** self.t)
            v_hat = self.v[i] / (1.0 - self.beta2 ** self.t)
            p.data -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


# ---------------- PyTorch GPU Acceleration Bridge ----------------

def _to_torch_sequential(model: Sequential, dev: str) -> "nn.Sequential":
    t_layers = []
    for l in model.layers:
        if isinstance(l, Linear):
            tl = nn.Linear(l.in_features, l.out_features)
            with torch.no_grad():
                tl.weight.copy_(torch.tensor(l.W.data.T, dtype=torch.float32))
                tl.bias.copy_(torch.tensor(l.b.data.reshape(-1), dtype=torch.float32))
            t_layers.append(tl)
        elif isinstance(l, Conv2d):
            tc = nn.Conv2d(l.in_channels, l.out_channels, l.kernel_size, stride=l.stride, padding=l.padding)
            with torch.no_grad():
                tc.weight.copy_(torch.tensor(l.W.data, dtype=torch.float32))
                tc.bias.copy_(torch.tensor(l.b.data, dtype=torch.float32))
            t_layers.append(tc)
        elif isinstance(l, MaxPool2d):
            t_layers.append(nn.MaxPool2d(l.kernel_size, stride=l.stride))
        elif isinstance(l, Flatten):
            t_layers.append(nn.Flatten())
        elif isinstance(l, ReLU):
            t_layers.append(nn.ReLU())
        elif isinstance(l, Sigmoid):
            t_layers.append(nn.Sigmoid())
        elif isinstance(l, Tanh):
            t_layers.append(nn.Tanh())
        elif isinstance(l, Softmax):
            t_layers.append(nn.Softmax(dim=-1))
        else:
            raise ValueError(f"PyTorch bridge does not support layer {type(l).__name__}")
    return nn.Sequential(*t_layers).to(dev)


def _sync_from_torch(model: Sequential, t_model: "nn.Sequential") -> None:
    for l, tl in zip(model.layers, t_model):
        if isinstance(l, Linear):
            l.W.data = tl.weight.detach().cpu().numpy().T.astype(np.float64)
            l.b.data = tl.bias.detach().cpu().numpy().reshape(1, -1).astype(np.float64)
        elif isinstance(l, Conv2d):
            l.W.data = tl.weight.detach().cpu().numpy().astype(np.float64)
            l.b.data = tl.bias.detach().cpu().numpy().astype(np.float64)


def train_karo(
    model: Sequential,
    X: Any,
    y: Any,
    epochs: int = 200,
    lr: float = 0.05,
    loss: str = "mse",
    optimizer: str = "adam",
    device: str = "auto",
    batch_size: Optional[int] = None,
    verbose: bool = True,
    log_every: int = 50,
) -> Dict[str, Any]:
    X_t = X if isinstance(X, Tensor) else Tensor(X, requires_grad=False)
    y_t = y if isinstance(y, Tensor) else Tensor(y, requires_grad=False)
    if int(epochs) <= 0:
        raise ValueError('epochs must be > 0')
    if X_t.shape[0] == 0 or X_t.shape[0] != y_t.shape[0]:
        raise ValueError(f'X rows ({X_t.shape[0]}) and y rows ({y_t.shape[0]}) must match and be > 0')

    # Automatic GPU/PyTorch execution if available & compatible
    if HAS_TORCH and device != "numpy":
        info = gpu_check()
        dev = info["device"] if device == "auto" else device
        try:
            t_model = _to_torch_sequential(model, dev)
            X_pt = torch.tensor(X_t.data, dtype=torch.float32, device=dev)
            y_pt = torch.tensor(y_t.data, dtype=torch.float32, device=dev)
            opt = torch.optim.Adam(t_model.parameters(), lr=lr) if optimizer.lower() == "adam" else torch.optim.SGD(t_model.parameters(), lr=lr)
            is_ce = loss.lower() in ("ce", "cross_entropy")
            loss_fn = nn.CrossEntropyLoss() if is_ce else nn.MSELoss()
            if is_ce and y_pt.ndim == 2:
                y_pt = torch.argmax(y_pt, dim=1)

            history = []
            for epoch in range(1, int(epochs) + 1):
                opt.zero_grad()
                out = t_model(X_pt)
                lv = loss_fn(out, y_pt)
                lv.backward()
                opt.step()
                val = float(lv.item())
                history.append(val)
                if verbose and int(log_every) > 0 and (epoch == 1 or epoch % int(log_every) == 0 or epoch == int(epochs)):
                    print(f"[Epoch {epoch}/{epochs} | {dev.upper()}] Loss: {val:.6f}")
            _sync_from_torch(model, t_model)
            return {"final_loss": history[-1], "history": history, "device": dev, "backend": "pytorch"}
        except Exception as pt_err:
            print(f'[PyTorch Fallback Warning] {pt_err} — NumPy CPU backend use ho raha hai.')

    opt_name = optimizer.lower()
    if opt_name not in ("adam", "sgd"):
        raise ValueError(f"Unsupported optimizer '{optimizer}'. Use 'adam' or 'sgd'.")
    if int(log_every) < 0:
        raise ValueError("log_every must be >= 0")
    opt = Adam(model.parameters(), lr=lr) if opt_name == "adam" else SGD(model.parameters(), lr=lr)
    loss_fn = cross_entropy_loss if loss.lower() in ("ce", "cross_entropy") else mse_loss
    history: List[float] = []
    for epoch in range(1, int(epochs) + 1):
        if batch_size is not None and int(batch_size) < X_t.shape[0]:
            batches = batch_banao(X_t, y_t, batch_size=int(batch_size), shuffle=True)
            ep_losses = []
            for b in batches:
                opt.zero_grad()
                out = model.forward(b["X"])
                bloss = loss_fn(out, b["y"])
                bloss.backward()
                opt.step()
                ep_losses.append(bloss.item())
            lv = float(np.mean(ep_losses))
        else:
            opt.zero_grad()
            out = model.forward(X_t)
            loss_val = loss_fn(out, y_t)
            loss_val.backward()
            opt.step()
            lv = loss_val.item()
        history.append(lv)
        if verbose and int(log_every) > 0 and (epoch == 1 or epoch % int(log_every) == 0 or epoch == int(epochs)):
            print(f"[Epoch {epoch}/{epochs} | CPU] Loss: {lv:.6f}")

    return {"final_loss": history[-1] if history else 0.0, "history": history, "device": "cpu", "backend": "numpy"}


def andaaza(model: Sequential, X: Any) -> Tensor:
    X_t = X if isinstance(X, Tensor) else Tensor(X, requires_grad=False)
    return model.forward(X_t)


def sachai(y_pred: Any, y_true: Any) -> float:
    p = y_pred.data if isinstance(y_pred, Tensor) else np.array(y_pred, dtype=np.float64)
    t = y_true.data if isinstance(y_true, Tensor) else np.array(y_true, dtype=np.float64)
    if p.size == 0 or t.size == 0:
        raise ValueError("Accuracy nikalne ke liye khali data nahi de sakte.")
    if p.ndim == 2 and p.shape[1] > 1:
        p_cls = np.argmax(p, axis=1)
        t_cls = np.argmax(t, axis=1) if (t.ndim == 2 and t.shape[1] > 1) else t.reshape(-1)
    else:
        p_cls = (p.reshape(-1) >= 0.5).astype(int)
        t_cls = (t.reshape(-1) >= 0.5).astype(int)
    return float(np.mean(p_cls == t_cls))


def model_bachao(model: Sequential, path: str) -> str:
    if not isinstance(model, Sequential) or not model.layers:
        raise ValueError("Empty model ko save nahi kiya ja sakta.")
    parent = os.path.dirname(os.path.abspath(path))
    if parent and not os.path.exists(parent):
        os.makedirs(parent, exist_ok=True)
    payload = model.to_dict()
    payload["format_version"] = "sutra-1.0"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return path


def model_uthao(path: str) -> Sequential:
    with open(path, "r", encoding="utf-8") as f:
        spec = json.load(f)
    if not isinstance(spec, dict) or spec.get("type") != "Sequential" or not isinstance(spec.get("layers"), list) or len(spec["layers"]) == 0:
        raise ValueError("Invalid or empty Sutra model JSON schema.")
    layer_map = {"ReLU": ReLU, "Sigmoid": Sigmoid, "Tanh": Tanh, "Softmax": Softmax, "Flatten": Flatten}
    layers: List[Layer] = []
    for lspec in spec["layers"]:
        if not isinstance(lspec, dict) or "type" not in lspec:
            raise ValueError("Invalid layer specification in model JSON.")
        lt = lspec["type"]
        if lt == "Linear":
            l = Linear(lspec["in_features"], lspec["out_features"])
            W_t = Tensor(lspec["W"], requires_grad=True)
            b_t = Tensor(lspec["b"], requires_grad=True)
            if W_t.shape != (l.in_features, l.out_features) or b_t.shape != (1, l.out_features):
                raise ValueError(f"Linear weight/bias shape mismatch in saved model")
            l.W, l.b = W_t, b_t
            layers.append(l)
        elif lt == "Conv2d":
            l = Conv2d(lspec["in_channels"], lspec["out_channels"], lspec["kernel_size"], lspec["stride"], lspec["padding"])
            l.W = Tensor(lspec["W"], requires_grad=True)
            l.b = Tensor(lspec["b"], requires_grad=True)
            layers.append(l)
        elif lt == "MaxPool2d":
            layers.append(MaxPool2d(lspec["kernel_size"], lspec["stride"]))
        elif lt == "SelfAttention":
            sa = SelfAttention(lspec["embed_dim"])
            for proj, key in [(sa.q_proj, "q"), (sa.k_proj, "k"), (sa.v_proj, "v"), (sa.out_proj, "out")]:
                proj.W = Tensor(lspec[key]["W"], requires_grad=True)
                proj.b = Tensor(lspec[key]["b"], requires_grad=True)
            layers.append(sa)
        elif lt in layer_map:
            layers.append(layer_map[lt]())
        else:
            raise ValueError(f"Unknown layer type: {lt}")
    return Sequential(layers)


# ---------------- Data Preprocessing ----------------

def csv_lo(path: str, has_header: bool = True) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        reader = list(csv.reader(f))
    if not reader:
        return {"headers": [], "rows": []}
    headers = reader[0] if has_header else [f"col_{i}" for i in range(len(reader[0]))]
    raw_rows = reader[1:] if has_header else reader
    parsed = []
    for r in raw_rows:
        if not r:
            continue
        row_vals = []
        for c in r:
            try:
                row_vals.append(float(c))
            except ValueError:
                row_vals.append(c)
        parsed.append(row_vals)
    return {"headers": headers, "rows": parsed}


def csv_xy(path: str, target: Union[int, str] = -1) -> Dict[str, Any]:
    data = csv_lo(path, has_header=True)
    headers, rows = data["headers"], data["rows"]
    if not headers:
        raise ValueError("CSV file khali hai ya headers nahi hain.")
    if isinstance(target, str):
        if target not in headers:
            raise ValueError(f"Target column '{target}' nahi mila. Available columns: {headers}")
        t_idx = headers.index(target)
    else:
        t_idx = int(target) if int(target) >= 0 else len(headers) + int(target)
        if not (0 <= t_idx < len(headers)):
            raise ValueError(f"Target index {target} out of range for columns {headers}")
    X_list, y_list, skipped_rows = [], [], []
    for row_num, r in enumerate(rows, start=2):
        if len(r) != len(headers):
            skipped_rows.append(row_num)
            continue
        try:
            x_row = [float(v) for i, v in enumerate(r) if i != t_idx]
            y_val = [float(r[t_idx])]
            X_list.append(x_row)
            y_list.append(y_val)
        except (ValueError, TypeError):
            skipped_rows.append(row_num)
    if skipped_rows:
        print(f"[CSV Warning] {len(skipped_rows)} kharab/adhoori rows skip ki gayin (rows: {skipped_rows[:10]})")
    if not X_list:
        raise ValueError("CSV mein koi valid numeric row nahi mili.")
    return {"X": Tensor(X_list), "y": Tensor(y_list), "headers": headers, "skipped_rows": skipped_rows}


def normalize(X: Any) -> Dict[str, Any]:
    arr = X.data if isinstance(X, Tensor) else np.array(X, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("Khali data ko normalize nahi kiya ja sakta.")
    mn = arr.min(axis=0, keepdims=True)
    mx = arr.max(axis=0, keepdims=True)
    denom = np.where((mx - mn) == 0, 1.0, mx - mn)
    return {"data": Tensor((arr - mn) / denom), "min": mn.tolist(), "max": mx.tolist()}


def standardize(X: Any) -> Dict[str, Any]:
    arr = X.data if isinstance(X, Tensor) else np.array(X, dtype=np.float64)
    if arr.size == 0:
        raise ValueError('Khali data ko standardize nahi kiya ja sakta.')
    if arr.ndim == 0:
        arr = arr.reshape(1, 1)
    elif arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    mean = arr.mean(axis=0, keepdims=True)
    std = np.where(arr.std(axis=0, keepdims=True) == 0, 1.0, arr.std(axis=0, keepdims=True))
    return {"data": Tensor((arr - mean) / std), "mean": mean.tolist(), "std": std.tolist()}


def banto(X: Any, y: Any, test_size: float = 0.2, seed: int = 42) -> Dict[str, Tensor]:
    X_arr = X.data if isinstance(X, Tensor) else np.array(X, dtype=np.float64)
    y_arr = y.data if isinstance(y, Tensor) else np.array(y, dtype=np.float64)
    if not (0.0 < float(test_size) < 1.0):
        raise ValueError('test_size must be strictly between 0 and 1')
    n = X_arr.shape[0]
    if n < 2:
        raise ValueError("Data ko train aur test mein bantne ke liye kam se kam 2 rows chahiye.")
    idx = np.random.default_rng(int(seed)).permutation(n)
    split = min(n - 1, max(1, int(n * (1.0 - float(test_size)))))
    return {
        "X_train": Tensor(X_arr[idx[:split]]),
        "y_train": Tensor(y_arr[idx[:split]]),
        "X_test": Tensor(X_arr[idx[split:]]),
        "y_test": Tensor(y_arr[idx[split:]]),
    }


def one_hot(y: Any, classes: Optional[int] = None) -> Tensor:
    arr = np.array(y.data if isinstance(y, Tensor) else y, dtype=int).reshape(-1)
    if arr.size == 0:
        raise ValueError('one_hot requires non-empty labels')
    if np.any(arr < 0):
        raise ValueError("one_hot labels cannot be negative")
    c = int(classes) if classes is not None else int(arr.max() + 1)
    if c <= 0 or np.any(arr >= c):
        raise ValueError(f"one_hot labels must be in range [0, {c - 1}]")
    out = np.zeros((arr.shape[0], c), dtype=np.float64)
    out[np.arange(arr.shape[0]), arr] = 1.0
    return Tensor(out)


# ---------------- Batch DataLoader ----------------

def batch_banao(X: Any, y: Any, batch_size: int = 32, shuffle: bool = True) -> List[Dict[str, Tensor]]:
    X_arr = X.data if isinstance(X, Tensor) else np.array(X, dtype=np.float64)
    y_arr = y.data if isinstance(y, Tensor) else np.array(y, dtype=np.float64)
    n = X_arr.shape[0]
    idx = np.random.permutation(n) if shuffle else np.arange(n)
    batches = []
    if int(batch_size) <= 0:
        raise ValueError('batch_size must be > 0')
    bs = int(batch_size)
    for start in range(0, n, bs):
        b_idx = idx[start : start + bs]
        batches.append({"X": Tensor(X_arr[b_idx]), "y": Tensor(y_arr[b_idx])})
    return batches
