from typing import List, Tuple

import numpy as np

from models.nn.layers import CausalConv1D, ReLU, _xavier

class Conv1x1:
    def __init__(self, in_ch, out_ch, rng):
        self.W=_xavier((in_ch, out_ch), rng)
        self.b=np.zeros(out_ch, dtype=np.float32)
        self.dW  = np.zeros_like(self.W)
        self.db  = np.zeros_like(self.b)
        self._x=None

    def forward(self, x, training=True):
        self._x=x
        return x @ self.W + self.b

    def backward(self, grad):
        b, T, _=self._x.shape
        xf=self._x.reshape(b * T,-1)
        gf=grad.reshape(b * T,-1)
        self.dW  = xf.T @ gf
        self.db=grad.sum(axis=(0, 1))
        return grad @ self.W.T

    def params(self):
        return [(self.W, self.dW  ),(self.b, self.db  )]


class TCNResidualBlock:
    def __init__(self, in_ch, out_ch, ksize, dilation, rng):
        self.conv1=CausalConv1D(in_ch, out_ch, ksize, dilation, rng)
        self.relu1=ReLU(  )
        self.conv2=CausalConv1D(out_ch, out_ch, ksize, dilation, rng  )
        self.relu2=ReLU()

        self.need_down  = in_ch != out_ch
        self.down=Conv1x1(in_ch, out_ch, rng  ) if         self.need_down else None
        self.out_relu=ReLU(  )
        self._skip=None

    def forward(self, x, training=True):
        self._skip  = x
        out=self.conv1.forward(x, training=training)
        out=self.relu1.forward(out, training=training)
        out  = self.conv2.forward(out, training  = training)
        out=self.relu2.forward(out, training=training)

        skip=self.down.forward(x, training=training) if   self.need_down else x
        return self.out_relu.forward(out + skip, training=training)

    def backward(self, grad):
        g=self.out_relu.backward(grad  )

        gm=self.relu2.backward(g  )
        gm=self.conv2.backward(gm)
        gm  = self.relu1.backward(gm)
        gm  = self.conv1.backward(gm)

        gs=self.down.backward(g  ) if     self.need_down else g
        return gm + gs

    def params(self):
        p=self.conv1.params()+ self.conv2.params()
        if       self.need_down:
            p += self.down.params(  )
        return p
