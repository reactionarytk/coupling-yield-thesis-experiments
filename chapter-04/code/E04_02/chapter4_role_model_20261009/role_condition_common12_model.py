"""Chapter-4 role-condition model with a separate electronic feature adapter."""
import math

import torch
import torch.nn as nn

from model import RoleModel


class RoleModelCommon12(RoleModel):
    """Retain the existing geometry path and add one six-value QM path per role.

    Zero electronic vectors make the added pathway an exact no-op. xTB and DFT
    arms therefore share the same model shape and initialization as the control.
    """

    def __init__(self, prep, config):
        super().__init__(prep, config)
        d = config.get("dim", 16)
        self.electronic_boryl = nn.Linear(6, d, bias=False)
        self.electronic_leaving = nn.Linear(6, d, bias=False)
        self.register_buffer("qeb", torch.tensor(prep["qeb"], dtype=torch.float32))
        self.register_buffer("qel", torch.tensor(prep["qel"], dtype=torch.float32))

    def forward(self, b, l, c, pair=None, cached=True):
        if cached:
            ub, ib = torch.unique(b, return_inverse=True)
            ul, il = torch.unique(l, return_inverse=True)
            uc, ic = torch.unique(c, return_inverse=True)
            sb = self.eb(self.fb[ub])[ib]
            sl = self.el(self.fl[ul])[il]
            if self.center_fp:
                cb = self.ecb(self.fcb[ub])[ib]
                cl = self.ecl(self.fcl[ul])[il]
            qb = (self.pb(self.qb[ub])[ib]
                  + self.electronic_boryl(self.qeb[ub])[ib])
            ql = (self.pl(self.ql[ul])[il]
                  + self.electronic_leaving(self.qel[ul])[il])
            hc = self.ec(self.cond[uc])[ic]
            if self.clookup is not None:
                hc = hc + self.clookup(uc)[ic]
        else:
            sb = self.eb(self.fb[b])
            sl = self.el(self.fl[l])
            if self.center_fp:
                cb = self.ecb(self.fcb[b])
                cl = self.ecl(self.fcl[l])
            qb = self.pb(self.qb[b]) + self.electronic_boryl(self.qeb[b])
            ql = self.pl(self.ql[l]) + self.electronic_leaving(self.qel[l])
            hc = self.ec(self.cond[c])
            if self.clookup is not None:
                hc = hc + self.clookup(c)
        if self.config.get("gated", True):
            zb = sb + torch.sigmoid(self.gb(hc)) * qb
            zl = sl + torch.sigmoid(self.gl(hc)) * ql
        else:
            zb = sb + qb
            zl = sl + ql
        if self.center_fp:
            zb = zb + torch.sigmoid(self.gcb(hc)) * cb
            zl = zl + torch.sigmoid(self.gcl(hc)) * cl
        pred = (self.fc(hc).squeeze(1)
                + (self.ab(hc) * zb).sum(1) / self.scale
                + (self.al(hc) * zl).sum(1) / self.scale)
        pred = pred + (self.u(zb) * self.v(zl) * self.gi(hc)).sum(1) / math.sqrt(
            self.config.get("rank", 4))
        if self.pair_bias is not None and pair is not None:
            pred = pred + self.pair_bias(pair).squeeze(1) - self.pair_bias.weight.mean()
        if self.condition_bias is not None:
            pred = pred + self.condition_bias(c).squeeze(1) - self.condition_bias.weight.mean()
        if self.pc_pair is not None and pair is not None:
            ep = self.pc_pair(pair) - self.pc_pair.weight.mean(0)
            ec = self.pc_cond(c) - self.pc_cond.weight.mean(0)
            pred = pred + self.pc_scale * (ep * ec).sum(1) / (ep.shape[1] ** .5)
        return pred
