"""Validate registered motion of a held-out near-rain group from actual decode."""
from pathlib import Path
import argparse
import numpy as np
import active_rain as w


def review(folder):
    base=w.read(folder/'render/delivery/variants/variant-002.mp4')
    rain=w.read(folder/'render/delivery/variants/variant-005.mp4')
    diff=np.abs((rain.astype(np.float32)-base)@w.LUMA)
    source=base@w.LUMA
    _seed,_n,fall,wind,heading,*_=w.RAIN_DEPTH[-1]
    drops=w.DROP_POP[-1][::2]
    def coordinates(i):
        x0,y0,f,glint,bearing=drops.T
        y=(y0+i*fall*f)%(w.H+94)-47
        x=(x0-i*wind*f+4.0*np.sin(bearing+i*.053))%(w.W+68)-34
        length=heading*f*(.76+.35*glint)
        offset=length*(.09+.24*(wind/3.)+.09*(x/w.W))
        return np.stack((x+offset*.45,y-length*.45),axis=1)
    speed=[]
    matched=[]
    frozen=[]
    previous=[]
    for i in range(2,w.N-1,3):
        before,after=coordinates(i),coordinates(i+1)
        for original,step in zip(before,after,strict=True):
            x,y=np.rint(original).astype(int)
            xx,yy=np.rint(step).astype(int)
            if not (4<x<w.W-4 and 16<y<168 and 4<xx<w.W-4 and 16<yy<168
                    and 7.<yy-y<19. and source[i,y,x]<144 and source[i+1,yy,xx]<144):
                continue
            v=float(np.max(diff[i,y-1:y+2,x-1:x+2]))
            if v<3.:
                continue
            hit=float(np.max(diff[i+1,yy-1:yy+2,xx-1:xx+2]))
            still=float(np.max(diff[i+1,y-1:y+2,x-1:x+2]))
            speed.append(float(np.linalg.norm(step-original)))
            matched.append(hit)
            frozen.append(still)
            previous.append(v)
    if len(speed)<90:
        raise ValueError('Insufficient same particle adjacent-frame tracks for readback')
    report={'actual_comparison':'hypit air-only relative to hypit wetness without optical particles',
        'condition':'alternate fixed seed samples visible in first frame, non-wrap near-field with darker backlight',
        'adjacent_pairs':len(speed),'projected_path_speed_median_pixels_per_frame':float(np.median(speed)),
        'measured_next_position_luma':float(np.median(matched)),'measured_stale_position_luma':float(np.median(frozen)),
        'next_position_above_3':int(np.count_nonzero(np.asarray(matched)>3.)),
        'stale_position_above_3':int(np.count_nonzero(np.asarray(frozen)>3.))}
    w.dump(folder/'rain-trajectory-readback.json',report)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    print(review(parser.parse_args().folder))
