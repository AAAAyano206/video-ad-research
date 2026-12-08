#!/usr/bin/env python3
"""Read ordered brake-light outputs using only the finished clips and tracked anchors."""

import json
from pathlib import Path

import numpy as np

from rain_contact import HERE, ROOT, module


def main():
    readback = module('scene_measure', HERE.parent/'measure.py')
    folder = ROOT/'research/funding-pilot/lamp/evidence'
    transfer = readback.load(folder/'transfer.json')['actual_hypit']['outputs']
    orders = readback.load(folder/'warm-orders.json')['hypit']['outputs']
    paths = {'base': folder/'original-h3-hypit.mp4', 'control': folder/'moving-wet-brake.mp4',
             'first_soft': folder/'first-soft-second-strong.mp4', 'first_strong': folder/'first-strong-second-soft.mp4'}
    authenticated = {k: v['file_sha256'] for k,v in (('base',transfer['master']),('control',transfer['improved']),
                                                     ('first_soft',orders['improved']),('first_strong',orders['ab']))}
    if any(readback.digest(path)!=authenticated[k] for k,path in paths.items()):
        raise ValueError('The published probe differs from the actual archival Hypit outputs')
    anchors = np.asarray(readback.load(folder/'frozen-inputs.json')['anchors'])
    yy, xx = np.ogrid[:384,:576]

    def read(i, frames):
        ix,iy,ox,oy,iw,ih,ow,oh,fx,fy,fw,fh = (np.interp(i,anchors[:,0],value) for value in anchors[:,1:].T)
        lenses = np.logical_or.reduce([readback.ellipse(xx,yy,x,y,.55*w,.55*h) for x,y,w,h in
                                      ((ix,iy,iw,ih),(ox,oy,ow,oh),(fx,fy,fw,fh))])
        wet = readback.ellipse(xx,yy,(ix+ox)/2.+6.,354.,35.,14.)
        top = yy[:,0]<96
        result = {}
        for role in ('control','first_soft','first_strong'):
            delta = frames[role].astype(np.float32)-frames['base']
            y = readback.luma(delta)
            result[role] = {'lens': float(y[lenses].mean()), 'wet_road': float(y[wet].mean()),
                            'outside_top_rgbmae': float(readback.rgbmae(delta[top]).mean())}
        return result

    manifest, rows = readback.paired_rows(paths, read)
    region_names = ('lens','wet_road')
    ranges = ((35,56,'first_strong','first_soft'),(78,104,'first_soft','first_strong'))
    windows = []
    for begin,end,first,second in ranges:
        subset = rows[begin:end+1]
        response = {region: float(np.median([row[first][region]-row[second][region] for row in subset]))
                    for region in region_names}
        windows.append({'frame_range': [begin,end], 'frames': len(subset), 'strong_order': first, 'weak_order': second,
                        'median_strong_minus_weak_luma': response, 'passed': all(v > .30 for v in response.values())})
    gap = {region: float(np.median([abs(row['first_soft'][region]-row['first_strong'][region]) for row in rows[64:72]]))
           for region in region_names}
    result = {'source_kind': 'fresh matched readback of four archived Hypit clips', 'new_h3_calls': 0, 'new_hypit_outputs': 0,
              'protocol_sha256': readback.digest(HERE/'LAMP-PROTOCOL.md'), 'script_sha256': readback.digest(Path(__file__)),
              'windows': windows, 'eight_frame_gap_median_absolute_difference': gap,
              'gap_passed': all(v<=.50 for v in gap.values()), 'manifest': manifest,
              'top_rgbmae_p95': {role: float(np.percentile([row[role]['outside_top_rgbmae'] for row in rows],95))
                                 for role in ('control','first_soft','first_strong')}, 'frame_readback': rows}
    (HERE/'wet-lamp-results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ('windows','eight_frame_gap_median_absolute_difference','gap_passed',
                                            'top_rgbmae_p95')},indent=2))


if __name__ == '__main__':
    main()
