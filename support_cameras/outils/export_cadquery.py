"""Même géométrie que le script Fusion, construite avec CadQuery : export STL / STEP et
contrôle (volume, encombrement). Usage : python export_cadquery.py [--gabarit]"""
import os
import sys

import cadquery as cq

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ICI, "..", "SupportCameras"))
import SupportCameras as S  # noqa: E402


class NoyauCadQuery:
    def box(self, x0, x1, y0, y1, z0, z1):
        return cq.Solid.makeBox(x1 - x0, y1 - y0, z1 - z0, cq.Vector(x0, y0, z0))

    def cyl(self, p, d, r, length):
        return cq.Solid.makeCylinder(r, length, cq.Vector(*p), cq.Vector(*d))

    def hexa(self, centre, sur_plats, z0, z1):
        return (cq.Workplane("XY").workplane(offset=z0).center(*centre)
                .polygon(6, sur_plats / 0.8660254).extrude(z1 - z0).val())

    def fuse(self, a, b):
        return a.fuse(b).clean()

    def cut(self, a, b):
        return a.cut(b).clean()

    def place(self, s, angle, t):
        return s.rotate(cq.Vector(0, 0, 0), cq.Vector(0, 0, 1), angle).translate(cq.Vector(*t))

    def rot_x(self, s, angle):
        return s.rotate(cq.Vector(0, 0, 0), cq.Vector(1, 0, 0), angle)


def main():
    S.GABARIT_SEUL = "--gabarit" in sys.argv
    nom = "gabarit_camera" if S.GABARIT_SEUL else "support_stereo"
    solide = S.construire(NoyauCadQuery())
    bb = solide.BoundingBox()
    print(f"{nom} : {bb.xlen:.1f} x {bb.ylen:.1f} x {bb.zlen:.1f} mm, z min {bb.zmin:.2f}, "
          f"volume {solide.Volume() / 1000:.1f} cm3, valide {solide.isValid()}, "
          f"{len(solide.Solids())} solide(s)")
    out = os.path.join(ICI, "..")
    cq.exporters.export(solide, os.path.join(out, nom + ".stl"), tolerance=0.02,
                        angularTolerance=0.1)
    cq.exporters.export(solide, os.path.join(out, nom + ".step"))


if __name__ == "__main__":
    main()
