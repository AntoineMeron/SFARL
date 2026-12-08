"""Faux module adsk (sémantique de l'API Fusion, calculs par CadQuery, unités cm) pour
vérifier que NoyauFusion produit le même solide que NoyauCadQuery."""
import math, sys, types
import numpy as np, cadquery as cq

class Point3D:
    def __init__(s, x, y, z): s.x, s.y, s.z = x, y, z
    @staticmethod
    def create(x=0, y=0, z=0): return Point3D(x, y, z)
class Vector3D(Point3D):
    @staticmethod
    def create(x=0, y=0, z=0): return Vector3D(x, y, z)
class OrientedBoundingBox3D:
    @staticmethod
    def create(c, ld, wd, l, w, h):
        o = OrientedBoundingBox3D(); o.c, o.ld, o.wd, o.l, o.w, o.h = c, ld, wd, l, w, h; return o
class Matrix3D:
    def __init__(s): s.m = np.eye(4)
    @staticmethod
    def create(): return Matrix3D()
    def setToRotation(s, a, ax, o):
        ax = np.array([ax.x, ax.y, ax.z]); ax = ax / np.linalg.norm(ax)
        K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
        R = np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K
        s.m = np.eye(4); s.m[:3, :3] = R; return True
    @property
    def translation(s): return Vector3D(*s.m[:3, 3])
    @translation.setter
    def translation(s, v): s.m[:3, 3] = [v.x, v.y, v.z]
class Body:
    def __init__(s, shape): s.shape = shape
class TemporaryBRepManager:
    @staticmethod
    def get(): return TemporaryBRepManager()
    def createBox(s, o):
        ld = np.array([o.ld.x, o.ld.y, o.ld.z]); wd = np.array([o.wd.x, o.wd.y, o.wd.z]); hd = np.cross(ld, wd)
        b = cq.Solid.makeBox(o.l, o.w, o.h, cq.Vector(-o.l/2, -o.w/2, -o.h/2))
        M = np.eye(4); M[:3, 0], M[:3, 1], M[:3, 2] = ld, wd, hd; M[:3, 3] = [o.c.x, o.c.y, o.c.z]
        return Body(b.transformGeometry(cq.Matrix(M.tolist())))
    def createCylinderOrCone(s, p1, r1, p2, r2):
        d = cq.Vector(p2.x-p1.x, p2.y-p1.y, p2.z-p1.z)
        return Body(cq.Solid.makeCylinder(r1, d.Length, cq.Vector(p1.x, p1.y, p1.z), d.normalized()))
    def copy(s, b): return Body(b.shape.copy())
    def booleanOperation(s, t, tool, kind):
        t.shape = {0: t.shape.cut, 1: t.shape.intersect, 2: t.shape.fuse}[kind](tool.shape).clean(); return True
    def transform(s, b, M): b.shape = b.shape.transformGeometry(cq.Matrix(M.m.tolist())); return True

core = types.ModuleType("adsk.core"); fusion = types.ModuleType("adsk.fusion"); adsk = types.ModuleType("adsk")
for k in ("Point3D", "Vector3D", "OrientedBoundingBox3D", "Matrix3D"): setattr(core, k, globals()[k])
fusion.TemporaryBRepManager = TemporaryBRepManager
fusion.BooleanTypes = types.SimpleNamespace(DifferenceBooleanType=0, IntersectionBooleanType=1, UnionBooleanType=2)
adsk.core, adsk.fusion = core, fusion
sys.modules.update({"adsk": adsk, "adsk.core": core, "adsk.fusion": fusion})

import os; ICI = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(ICI, "..", "SupportCameras"))
sys.path.insert(0, ICI)
import SupportCameras as S
from export_cadquery import NoyauCadQuery
for gab in (False, True):
    S.GABARIT_SEUL = gab
    f = S.construire(S.NoyauFusion()).shape
    c = S.construire(NoyauCadQuery())
    bf, bc = f.BoundingBox(), c.BoundingBox()
    print("gabarit" if gab else "support", "Fusion(cm3)", round(f.Volume(), 2), "CadQuery(cm3)", round(c.Volume()/1000, 2),
          "boites", [round(v*10, 2) for v in (bf.xmin, bf.xmax, bf.ymin, bf.ymax, bf.zmin, bf.zmax)],
          [round(v, 2) for v in (bc.xmin, bc.xmax, bc.ymin, bc.ymax, bc.zmin, bc.zmax)])
    diff = f.scale(10).cut(c).Volume() + c.cut(f.scale(10)).Volume()
    print("   volume de la difference (mm3) :", round(diff, 3))
