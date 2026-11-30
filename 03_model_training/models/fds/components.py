import torch
from torch import nn

def get_1d_sincos_pos_embed_from_grid_torch(embed_dim, pos):
    """
    embed_dim: output dimension for each position
    pos: a list of positions to be encoded: size (M,)
    out: (M, D)
    """
    assert embed_dim % 2 == 0
    omega = torch.arange(embed_dim // 2, dtype=float, device=pos.device)
    omega /= embed_dim / 2.
    omega = 1. / 10000**omega  # (D/2,)

    pos = pos.reshape(-1)  # (M,)
    out = torch.einsum('m,d->md', pos, omega)  # (M, D/2), outer product

    emb_sin = torch.sin(out) # (M, D/2)
    emb_cos = torch.cos(out) # (M, D/2)

    emb = torch.cat([emb_sin, emb_cos], dim=1)  # (M, D)
    return emb.double()

class FDS_loss(nn.Module):
    def __init__(self):
        super(FDS_loss, self).__init__()
        self.sigmoid = nn.Sigmoid()
        self.bce = nn.BCELoss()

    def pinball_loss(self, pred, target, tau):
        # Ensure no extra dimensions
        pred = pred.squeeze()
        target = target.squeeze()
        
        diff = pred - target
        mask = (diff.ge(0).float() - tau).detach()
        return (mask * diff).mean()

    def binary_loss(self, pred, target):
        pred = self.sigmoid(pred)
        return self.bce(pred, target)

    def forward(self, pred, target, tau):

        iwi_pred = pred[:,0]
        rural_pred = pred[:,1]

        iwi_target = target[:,0]
        rural_target = target[:,1]

        iwi_loss = self.pinball_loss(iwi_pred, iwi_target, tau)
        rural_loss = self.binary_loss(rural_pred, rural_target)
        
        return iwi_loss, rural_loss