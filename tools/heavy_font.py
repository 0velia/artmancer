"""Makes the heavy versions of Michroma (SIL OFL), as fonts with their own name.

Run it in a folder with michroma.ttf. Needs fonttools and shapely; the app uses Artmancer-Black.
"""
import sys
from fontTools.ttLib import TTFont
from fontTools.pens.recordingPen import DecomposingRecordingPen
from fontTools.pens.ttGlyphPen import TTGlyphPen
from shapely.geometry import Polygon
from shapely.ops import unary_union
from shapely import affinity
def rings(gs,name):
    pen=DecomposingRecordingPen(gs); gs[name].draw(pen); out=[];cur=[]
    def q(a,b,c,n=10): return [((1-t)**2*a[0]+2*t*(1-t)*b[0]+t*t*c[0],(1-t)**2*a[1]+2*t*(1-t)*b[1]+t*t*c[1]) for t in [i/n for i in range(1,n+1)]]
    for op,a in pen.value:
        if op=='moveTo': cur=[a[0]]
        elif op=='lineTo': cur.append(a[0])
        elif op=='qCurveTo':
            if a[-1] is None:
                p=list(a[:-1]); s=((p[-1][0]+p[0][0])/2,(p[-1][1]+p[0][1])/2); cur=[s]; a=p+[s]
            p=list(a)
            for i in range(len(p)-1):
                e=p[i+1] if i==len(p)-2 else ((p[i][0]+p[i+1][0])/2,(p[i][1]+p[i+1][1])/2)
                cur+=q(cur[-1],p[i],e)
        elif op=='closePath':
            if len(cur)>2: out.append(cur)
    return out
def area(r): return sum(r[i-1][0]*r[i][1]-r[i][0]*r[i-1][1] for i in range(len(r)))/2
def make(src,dst,name,gx,gy):
    f=TTFont(src); gs=f.getGlyphSet(); glyf=f['glyf']; hmtx=f['hmtx']; new={}
    cap=f['OS/2'].sCapHeight or 1450
    for g in f.getGlyphOrder():
        rs=rings(gs,g); adv,_=hmtx[g]
        if not rs: new[g]=(TTGlyphPen(None).glyph(),adv); continue
        big=max(rs,key=lambda r:abs(area(r))); sign=area(big)>0
        solid=unary_union([Polygon(r).buffer(0) for r in rs if (area(r)>0)==sign]); holes=[Polygon(r).buffer(0) for r in rs if (area(r)>0)!=sign]
        shape=solid.difference(unary_union(holes)) if holes else solid
        k=gx/gy   # wider strokes sideways than up and down
        shape=affinity.scale(shape,1/k,1,origin=(0,0)).buffer(gy,join_style='mitre',mitre_limit=2.2)
        shape=affinity.scale(shape,k,1,origin=(0,0))
        # back to the old height, so lines of text keep their place
        s=cap/(cap+2*gy); shape=affinity.translate(affinity.scale(shape,1,s,origin=(0,0)),gx*.75,gy*s).simplify(1.2)
        pen=TTGlyphPen(None)
        for poly in getattr(shape,'geoms',[shape]):
            for ring,cw in [(poly.exterior,True)]+[(h,False) for h in poly.interiors]:
                p=[(round(x),round(y)) for x,y in ring.coords[:-1]]
                if len(p)<3: continue
                if (area(p)<0)!=cw: p=p[::-1]
                pen.moveTo(p[0]); [pen.lineTo(q) for q in p[1:]]; pen.closePath()
        new[g]=(pen.glyph(),round(adv+gx*1.5) if adv else 0)
    for g,(gl,adv) in new.items(): glyf[g]=gl
    for g,(gl,adv) in new.items():
        gl.recalcBounds(glyf); hmtx[g]=(adv,getattr(gl,'xMin',0) or 0)
    for t in('fpgm','prep','cvt ','gasp','DSIG','hdmx','VDMX','LTSH'):
        if t in f: del f[t]
    for n in f['name'].names:
        if n.nameID in(1,3,4,6,16): f['name'].setName(name.replace(' ','') if n.nameID==6 else name,n.nameID,n.platformID,n.platEncID,n.langID)
    f.save(dst)
e = TTFont('michroma.ttf')['head'].unitsPerEm / 1000
for n,w in(('Medium',18),('Bold',36),('Black',52)): make('michroma.ttf',f'Artmancer-{n}.ttf',f'Artmancer {n}',w*e,w*.72*e)
