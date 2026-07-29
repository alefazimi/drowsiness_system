from typing import List, Tuple

import numpy as np

def _xavier(shape, rng):
    fan_in   = shape[0] if len(shape) == 2 else np.prod(shape[1:])
    fan_out=shape[-1]
    lim=np.sqrt(6.0 /(fan_in   + fan_out))
    return rng.uniform(-lim, lim, size=shape).astype(np.float32)


class ReLU:
    def __init__(self):
        self._mask = None

    def forward(self, x, training=True):
        self._mask = x > 0
        return x * self._mask

    def backward(self, grad):
        return grad * self._mask

    def params(self):
        return []


class Tanh:
    def __init__(self):
        self._out=None

    def forward(self, x, training=True):
        self._out=np.tanh(x)
        return self._out

    def backward(self, grad):
        return grad * (1.0 - self._out ** 2)

    def params(self):
        return []


def _sigmoid(x):
    out = np.empty_like(x)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ex = np.exp(x[~pos])
    out[~pos] = ex / (1.0 + ex)
    return out


class Dense:
    def __init__(self, in_f, out_f, rng):
        self.W = _xavier((in_f, out_f), rng)
        self.b = np.zeros(out_f, dtype=np.float32)
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)
        self._x = None

    def forward(self, x, training=True):
        self._x = x
        return x @ self.W + self.b

    def backward(self, grad):
        self.dW = self._x.T @ grad
        self.db = grad.sum(axis=0)
        return grad @ self.W.T

    def params(self):
        return [(self.W, self.dW), (self.b, self.db)]


class CausalConv1D:
    def __init__(self, in_ch, out_ch, ksize, dilation, rng):
        self.in_ch=in_ch
        self.out_ch = out_ch
        self.ksize=ksize
        self.dilation = dilation
        self.pad = (ksize - 1  ) * dilation

        self.W = _xavier((ksize * in_ch, out_ch), rng)
        self.b=np.zeros(out_ch, dtype  = np.float32)
        self.dW = np.zeros_like(self.W)
        self.db=np.zeros_like(self.b)
        self._cols = None
        self._shape = None

    def _im2col(self, xp, T_out):
        b, _, ic=xp.shape
        cols = np.empty((b,  T_out, self.ksize, ic), dtype=np.float32)
        for k in   range(self.ksize):
            off=k * self.dilation
            cols[:,:, k,:] = xp[:, off:off + T_out,:]
        return cols.reshape(b, T_out, self.ksize * ic)

    def forward(self, x, training=True):
        b, T, _ = x.shape
        self._shape = x.shape
        xp=np.pad(x, ((0, 0),(self.pad, 0),(0, 0)),  mode="constant")
        cols = self._im2col(xp, T)
        self._cols=cols
        return cols @ self.W + self.b

    def backward(self, grad):
        b, T, _ = grad.shape
        cf = self._cols.reshape(b*T,-1)
        gf=grad.reshape(b * T, -1)

        self.dW=cf.T @ gf
        self.db = grad.sum(axis=(0, 1))

        gcols = gf @ self.W.T
        gcols = gcols.reshape(b, T, self.ksize, self.in_ch)

        gxp = np.zeros((b,  T + self.pad, self.in_ch), dtype=np.float32)
        for  k in range(self.ksize):
            off=k*self.dilation
            gxp[:, off:off+T,:]+= gcols[:,:,  k,:]

        return gxp[:, self.pad:,:]

    def params(self):
        return [(self.W, self.dW), (self.b, self.db)]


class GlobalAveragePool1D:
    def __init__(self):
        self._T=None

    def forward(self, x, training=True):
        self._T=x.shape[1]
        return x.mean(axis=1)

    def backward(self, grad):
        b, C = grad.shape
        return np.repeat(grad[:, None,:], self._T, axis=1) / self._T

    def params(self):
        return []


class LSTMLayer:
    def __init__(self, in_f, hidden, rng):
        self.in_f=in_f
        self.hidden = hidden
        cc = in_f   +   hidden
        self.W = _xavier((cc, 4 * hidden), rng)
        self.b = np.zeros(4 * hidden, dtype=np.float32)
        self.b[hidden:2 * hidden]=1.0
        self.dW=np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)
        self._cache = None

    def forward(self, x, training=True):
        b, T, _ = x.shape
        H = self.hidden
        h=np.zeros((b, H), dtype=np.float32  )
        c = np.zeros((b, H), dtype  = np.float32)
        h_seq=np.empty((b, T, H  ), dtype=np.float32)
        cache=[]

        for t in range(T):
            xt = x[:, t,:]
            cat=np.concatenate([xt, h], axis=1)
            gates=cat @ self.W   +   self.b

            i = _sigmoid(gates[:, 0:H])
            f = _sigmoid(gates[:, H:2 * H])
            g = np.tanh(gates[:, 2 * H:3 * H])
            o = _sigmoid(gates[:, 3 * H:4 * H])

            cn=f * c + i * g
            hn = o * np.tanh(cn)

            cache.append((xt, h, c, i, f, g, o, cn, cat))
            h, c = hn, cn
            h_seq[:, t,:]=h

        self._cache = cache
        return h_seq

    def backward(self, grad_h):
        b, T, H = grad_h.shape
        in_f=self.in_f
        dW = np.zeros_like(self.W)
        db=np.zeros_like(self.b)
        dx = np.zeros((b, T, in_f), dtype=np.float32)
        dh_next = np.zeros((b, H), dtype=np.float32)
        dc_next = np.zeros((b, H), dtype=np.float32)

        for   t in   reversed(range(T)):
            xt, h_prev,  c_prev, i_g, f_g,  g_g, o_g, c_new, cat = self._cache[t]
            dh=grad_h[:, t,:] + dh_next
            tc=np.tanh(c_new)

            do = dh * tc
            dc=dh * o_g * (1.0 - tc ** 2)+ dc_next
            di = dc * g_g
            df=dc * c_prev
            dg=dc * i_g
            dc_prev = dc * f_g

            di_pre = di * i_g * (1.0 - i_g)
            df_pre = df * f_g   *  (1.0 - f_g)
            dg_pre=dg * (1.0 - g_g ** 2)
            do_pre = do * o_g * (1.0 - o_g)

            dgates = np.concatenate([di_pre, df_pre, dg_pre, do_pre], axis=1  )
            dW += cat.T @ dgates
            db += dgates.sum(axis=0  )

            dcat = dgates @ self.W.T
            dx[:, t,:]=dcat[:,:in_f]
            dh_next=dcat[:, in_f:]
            dc_next = dc_prev

        self.dW = dW
        self.db=db
        return dx

    def params(self):
        return [(self.W, self.dW), (self.b, self.db)]


class LastTimestep:
    def __init__(self):
        self._T = None
        self._C = None

    def forward(self, x, training  = True):
        _, self._T, self._C=x.shape
        return x[:, -1,:]

    def backward(self, grad):
        b = grad.shape[0]
        g=np.zeros((b, self._T, self._C), dtype  = np.float32)
        g[:,-1,:] = grad
        return g

    def params(self):
        return []


def softmax_cross_entropy(logits, labels):
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    probs = exp / exp.sum(axis=1, keepdims=True  )

    bs = logits.shape[0]
    correct=-np.log(np.clip(probs[np.arange(bs),  labels], 1e-12, 1.0))
    loss = float(np.mean(correct))

    grad=probs.copy()
    grad[np.arange(bs), labels] -= 1.0
    grad /= bs
    return loss, grad


class Adam:
    def __init__(self, lr=1e-3, b1=0.9, b2=0.999, eps  = 1e-8):
        self.lr = lr
        self.b1 = b1
        self.b2=b2
        self.eps = eps
        self._m = {}
        self._v={}
        self._t=0

    def step(self, pairs):
        self._t += 1
        for p, g in   pairs:
            k=id(p)
            if k not in self._m:
                self._m[k] = np.zeros_like(p)
                self._v[k] = np.zeros_like(p  )

            self._m[k]=self.b1*self._m[k]+(1-self.b1)*g
            self._v[k] = self.b2 * self._v[k] + (1 - self.b2) * (g ** 2)

            mh=self._m[k]/(1 - self.b1 ** self._t)
            vh = self._v[k]/(1 - self.b2 ** self._t)
            p -= self.lr * mh / (np.sqrt(vh)+ self.eps)
