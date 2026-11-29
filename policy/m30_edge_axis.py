"""Fixed-center close-view azimuth hypotheses for an edge-standing M30 nut."""
import math

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from . import vision

KEY=("nut",30)
EDGES=np.linspace(0.,math.pi,37,endpoint=False)
PITCH=Rotation.from_euler("y",math.pi/2.).as_matrix()


def observations(perception,obs,proposal):
    center=np.asarray(proposal["source"],float)
    floor=float(proposal.get("source_floor",vision.TABLE_Z))
    if perception.fixture is None or abs(floor-vision.TABLE_Z)>.005:
        return None
    cams={name:c for name,c in perception.cameras.items() if name in ("left","right")}
    if len(cams)<2:
        return None
    images={name:vision._decode(obs["images"][name]) for name in ("left","right","wrist")}
    if any(x is None for x in images.values()):
        return None
    candidates=vision._source_regions(cams,images,perception.goal_images,perception.fixture)
    wrist=vision.wrist_camera(obs["proprio"])
    pix=wrist.project(center)
    radii=np.max(np.abs(wrist.project(vision.SHAPES[KEY]*1.3+center)-pix),axis=0)+12
    lo=np.maximum([0,0],np.floor(pix-radii).astype(int))
    hi=np.minimum([640,360],np.ceil(pix+radii).astype(int)+1)
    if (hi-lo<14).any():
        return None
    image=images["wrist"]
    roi=np.zeros(image.shape[:2],np.uint8)
    roi[lo[1]:hi[1],lo[0]:hi[0]]=1
    b,g,r=cv2.split(image.astype(np.int16))
    gray=((np.abs(b-r)<34)&(np.abs(b-g)<24)&(r>56)&(b>69)).astype(np.uint8)
    gray=cv2.morphologyEx(gray&roi,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
    candidates["wrist"]=vision._blobs(gray,roi)
    cams["wrist"]=wrist
    prior=np.asarray(proposal["source_rotation"],float)
    actual=np.asarray(proposal["axis"],float)
    yaw=float(math.atan2(actual[1],actual[0])%math.pi)
    return center,cams,images,candidates,prior,yaw


def components(center,rot,cams,images,blobs):
    shape=vision.SHAPES[KEY]@rot.T+center
    values={}
    for name,cam in cams.items():
        xy=cam.project(shape)
        if (xy.min(0)<[3.,3.]).any() or (xy.max(0)>[636.,356.]).any():
            continue
        best=vision._blob_match(cam,shape,blobs.get(name,[]))
        scale=float(np.linalg.norm(np.ptp(xy,axis=0)))
        if best is None or scale<9 or best[0]>max(12.,.37*scale):
            continue
        rmse=best[0]/scale
        iou=vision._silhouette_similarity(xy,best[1][4],KEY)
        aperture=vision._opening_score(KEY,center,rot,{name:cam},{name:images[name]})
        score=2.7*iou-3.2*rmse+.44*aperture
        values[name]=(float(score),float(iou),float(aperture),float(rmse))
    return values


def probe(perception,obs,proposal):
    if (proposal["kind"],proposal["size"],proposal["destination"])!=("nut",30,"pocket"):
        return None
    if abs(proposal["axis"][2])>=.25:
        return None
    prepared=observations(perception,obs,proposal)
    if prepared is None:
        return None
    center,cams,images,blobs,prior,yaw=prepared
    before=components(center,prior,cams,images,blobs)
    terms=[]
    for direction in np.r_[EDGES,yaw,(yaw+math.pi/2)%math.pi]:
        orientation=vision.yaw_rotation(float(direction))@PITCH
        result=components(center,orientation,cams,images,blobs)
        if "wrist" not in result or not any(name in result for name in ("left","right")):
            continue
        wrist=result["wrist"][0]
        mates=[result[name][0] for name in ("left","right") if name in result]
        score=wrist+.80*float(np.mean(mates))
        terms.append((score,float(direction),orientation,result))
    if not terms:
        return None
    terms.sort(key=lambda t:t[0],reverse=True)
    score,direction,orientation,views=terms[0]
    overlap={name:float(values[0]-before[name][0]) for name,values in views.items() if name in before}
    gap=lambda a,b:float(np.degrees(np.arccos(np.clip(abs(math.cos(a-b)),0.,1.))))
    angle=gap(direction,yaw)
    second=next((v for v in terms[1:] if gap(direction,v[1])>22.),None)
    margin=score-second[0] if second is not None else 0.
    turns={name:v[1] for name in ("wrist","left","right") if
           (v:=max((v for v in terms if name in v[3]),key=lambda r:r[3][name][0],default=None)) is not None}
    side=[gap(v,direction) for k,v in turns.items() if k!="wrist"]
    pass_gate=(angle>=53 and margin>=.27 and overlap.get("wrist",-99.)>.20
               and max((x for k,x in overlap.items() if k!="wrist"),default=-99.)>.16
               and gap(turns.get("wrist",direction),direction)<22.
               and min(side,default=90.)<22. and views["wrist"][1]>=.53)
    axis=orientation[:,2]
    return dict(before=before,views=views,change_deg=angle,candidate_yaw=direction,margin=margin,
        view_improvement=overlap,view_modes_deg={k:float(np.degrees(v)) for k,v in turns.items()},
        guard=bool(pass_gate),proposal=dict(proposal,axis=axis.tolist(),source_rotation=orientation.tolist(),
            yaw=float(math.atan2(orientation[1,0],orientation[0,0])),source_pose="edge"))
