"""Single-swarm biplane phantom camera. Truth is used on the image formation side only."""
from collections import OrderedDict
from types import SimpleNamespace

import numpy as np
from scipy import ndimage

from marl.image_sensing import ImageSensor
from marl.v3.local_camera import ProjectedLumen, VIEW_AXES, RAY_LENGTH


class FrameLumen:
    """Wall features reconstructed from a pair of calibrated noisy intensity frames."""
    def __init__(self, frames, pixel, threshold):
        self.frames = frames
        self.pixel = pixel
        self.threshold = threshold
        self.mask = None
        self.offsets = np.arange(-40, 41)*.04

    def local_masks(self, pos):
        if self.mask is None:
            masks = []
            for axes, (image, origin) in zip(VIEW_AXES, self.frames):
                xy = (pos[list(axes)] - origin)[:, None] + self.offsets
                ix, iy = np.rint(xy/self.pixel).astype(int)
                inside_x = (ix>=0) & (ix<image.shape[0])
                inside_y = (iy>=0) & (iy<image.shape[1])
                blurred = ndimage.gaussian_filter(image, 1.)
                patch = blurred[np.ix_(ix.clip(0,image.shape[0]-1), iy.clip(0,image.shape[1]-1))].T
                masks.append((patch>self.threshold) & inside_x[None,:] & inside_y[:,None])
            self.mask = np.stack(masks)
        return self.mask

    def rays(self, pos):
        result = []
        for mask in self.local_masks(pos):
            for line in (mask[40,40:],mask[40,40::-1],mask[40:,40],mask[40::-1,40]):
                outside = np.flatnonzero(~line)
                result.append(.04*outside[0] if len(outside) else RAY_LENGTH)
        return np.array(result)


class BiplaneLumenCamera(ImageSensor):
    """Reuses the noisy optical renderer, detector, two-view association and one-frame delay."""
    include_map_labels = False
    contrast = .10

    def __init__(self, env, cam, seed):
        super().__init__(env, cam, seed)
        self.tiles = {}
        self.acquisitions = OrderedDict()
        self.capture = None
        self.overview_rng = np.random.default_rng([seed, 4103])

    def _background(self, origin, axes):
        view = VIEW_AXES.index(tuple(axes))
        width = self.cam.window_px
        centre = origin + width*self.cam.pixel_mm/2
        tile = tuple(np.floor(centre/18.).astype(int))
        key = (view, tile)
        if key not in self.tiles:
            anchor = np.zeros(3)
            anchor[axes] = (np.array(tile)+.5)*18.
            phantom = ProjectedLumen(self.env.transport.points,self.env.transport.ends,
                                     self.env.solution['radius_mm'],anchor)
            # Optical blur is applied in the renderer before sensor noise.
            self.tiles[key] = (ndimage.gaussian_filter(phantom.images[view].astype(np.float32),.8),
                               phantom.origins[view])
        image, corner = self.tiles[key]
        ix,iy = np.rint(((origin-corner)[:,None]+self.cam.pixel_mm*np.arange(width))/.04).astype(int)
        return self.cam.background-self.contrast+self.contrast*image[np.ix_(iy,ix)].T

    def _render(self, centre_uv, axes, prev_pos, pos):
        frame = super()._render(centre_uv, axes, prev_pos, pos)
        self.capture.append(frame)
        return frame

    def _acquire(self):
        # Wide-field fluorescence overview for locating the single released swarm.
        # Camera coverage is fixed by the phantom extent, not by the release coordinates.
        env = self.env
        positions = env.positions_mm[env.active]
        radii = env.body_radius[env.active]
        pixel = .12
        measured = []
        for axes in VIEW_AXES:
            world = env.transport.points[:,list(axes)]
            origin = np.floor(world.min(axis=0)/pixel)*pixel-2.
            shape = np.ceil((world.max(axis=0)+2.-origin)/pixel).astype(int)
            img = self.overview_rng.normal(.15,.01,tuple(shape)).astype(np.float32)
            for p,r in zip(positions,radii):
                uv = (p[list(axes)]-origin)/pixel
                lo = np.maximum(np.floor(uv).astype(int)-4,0)
                hi = np.minimum(np.ceil(uv).astype(int)+5,shape)
                if np.any(hi<=lo):
                    continue
                xx = np.arange(lo[0],hi[0])-uv[0]
                yy = np.arange(lo[1],hi[1])-uv[1]
                img[lo[0]:hi[0],lo[1]:hi[1]] += (r/.08)**2*np.exp(-(xx[:,None]**2+yy[None,:]**2)/2)
            measured.append(origin+pixel*np.array(np.unravel_index(img.argmax(),img.shape)))
        xy,xz = measured
        pos = np.array([(xy[0]+xz[0])/2,xy[1],xz[1]])
        self.track = np.tile(pos,(env.num_robots,1))

    def _observe_frame(self):
        if self.track is None:
            self._acquire()
        self.capture = []
        est = super()._observe_frame()
        assert len(self.capture)==2
        self.acquisitions[float(self.env.elapsed_s)] = FrameLumen(
            self.capture,self.cam.pixel_mm,self.cam.background-self.contrast/2)
        while len(self.acquisitions)>self.cfg.latency_steps+2:
            self.acquisitions.popitem(last=False)
        return est

    def observe(self):
        est = super().observe()
        return SimpleNamespace(pos=est.pos,vel=est.vel,particles=est.particles,
                               measured_axes=est.measured_axes,frame_time_s=est.frame_time_s)
