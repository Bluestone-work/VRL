import numpy as np

from marl.v3.local_camera import ProjectedLumen
from marl.v3.navigation_controls import OBS_SIZE
from scripts.v3.train_wall_policy import mask_features


def test_local_silhouettes_use_camera_centre_and_image_plane_order():
    tile=ProjectedLumen.__new__(ProjectedLumen)
    tile.origins=[np.zeros(2),np.zeros(2)]
    yy,xx=np.indices((120,120))
    tile.images=[(xx<62).astype('uint8'),(yy<65).astype('uint8')]
    masks=tile.local_masks(np.array([60.,45.,62.])*.04)
    assert masks.shape==(2,81,81)
    assert masks[0,40,40] and not masks[0,40,42]
    assert masks[1,40,40] and not masks[1,43,40]
    hist=np.zeros((4,OBS_SIZE+96),np.float32)
    hist[-1,0]=1.
    moves=hist[-1,OBS_SIZE:].reshape(12,8)
    moves[0,:3]=[.5,0.,0.]
    moves[1,:3]=[-.5,0.,0.]
    feats=mask_features(masks,hist)
    assert feats.shape==(12,22) and np.isfinite(feats).all()
    assert feats[0,2]<0 and feats[1,2]>0
    np.testing.assert_equal(feats[0,11:14],feats[1,11:14])
