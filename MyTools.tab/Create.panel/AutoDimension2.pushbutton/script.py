# -*- coding: utf-8 -*-
__title__ = u"AutoDimension 2"
__doc__ = u"""Auto-dimensioning for exterior and interior walls.
v9 - automatic exterior wall detection + one-click popup workflow.
Scratch copy of AutoDimension1 to sidestep __persistentengine__ code caching
while debugging -- delete once AutoDimension1 is confirmed fixed and merge
any further changes back into it.

Usage:
- Click AutoDimension 2. A popup offers:
    * Create dimensions now  -> everything is dimensioned in one run.
    * Place guide lines to adjust first -> guide lines are placed so you can
      move/copy them, then run AutoDimension 1 again to dimension along them.
- If guide lines already exist in the view, the popup is skipped and the
  dimensions are built straight away.

Exterior tiers (inner -> outer):
  1. openings (windows + doors)
  2. facade segments, merged across openings (breaks only at corners / jogs)
  3. the entire facade (one overall dimension)
Each tier references only its own (near) facade -- never across the building.
"""

# Keep the IronPython engine alive after main() returns so the modeless window
# and its Idling handler survive to run the Create Dimensions button.
__persistentengine__ = True

import math
import os
import clr

clr.AddReference("RevitAPI")
clr.AddReference("RevitAPIUI")

from Autodesk.Revit.DB import (
    FilteredElementCollector, BuiltInCategory,
    Dimension, DimensionType, Grid, FamilyInstance, Wall,
    XYZ, Line, Reference, ReferenceArray,
    ElementId, Transaction, TransactionGroup,
    Options, ViewPlan,
    PlanarFace, Solid, GeometryInstance,
    FailureProcessingResult, IFailuresPreprocessor,
    DatumEnds,
    HostObjectUtils, ShellLayerType,
    FamilyInstanceReferenceType,
    BuiltInParameter, CurveElement, SketchPlane, Plane,
    ModelLine, Category, GraphicsStyle, GraphicsStyleType,
    TextNote, TextNoteType, ElementTypeGroup,
    Color, Element,
)
try:
    # Unit API. Guarded on its own so a Revit version that renamed any of these
    # cannot stop the whole script from loading -- FORCE_CM_UNITS just no-ops.
    from Autodesk.Revit.DB import FormatOptions, UnitTypeId, SpecTypeId
    _UNITS_API = True
except Exception:
    _UNITS_API = False

try:
    # Shift state for placing interior guides. Guarded: without it placement
    # falls back to separate vertical and horizontal phases.
    clr.AddReference("System.Windows.Forms")
    from System.Windows.Forms import Control, Keys
    _SHIFT_API = True
except Exception:
    _SHIFT_API = False

from Autodesk.Revit.UI import ExternalEvent, IExternalEventHandler
from Autodesk.Revit.UI.Selection import ObjectType
from pyrevit import forms, script, revit


class DimFailureSwallower(IFailuresPreprocessor):
    """Automatically deletes problematic dimensions instead of showing a dialog."""

    def __init__(self):
        self.had_errors = []

    def PreprocessFailures(self, failuresAccessor):
        failures = failuresAccessor.GetFailureMessages()
        for f in failures:
            try:
                sev = f.GetSeverity()
                desc = f.GetDescriptionText()
                if sev == sev.Error:
                    self.had_errors.append(desc)
                    ids = f.GetFailingElementIds()
                    if ids and ids.Count > 0:
                        failuresAccessor.DeleteElements(ids)
                    else:
                        failuresAccessor.ResolveFailure(f)
                elif sev == sev.Warning:
                    failuresAccessor.DeleteWarning(f)
            except Exception:
                try:
                    failuresAccessor.ResolveFailure(f)
                except Exception:
                    pass
        return FailureProcessingResult.Continue


# Use pyrevit.revit accessors (not __revit__) so this module is import-safe
# (top-level runs without a UI command context).
doc = revit.doc
uidoc = revit.uidoc
view = revit.active_view
output = script.get_output()

OFFSET_1_MM = 1000   # Tier 1: continuous openings/details chain
OFFSET_2_MM = 2000   # Tier 2: continuous wall-plane chain
OFFSET_3_MM = 3000   # Tier 3: overall side-to-side chain

OFFSET_CHAIN_1_MM = 1500
OFFSET_CHAIN_GAP_MM = 700

# Balconies, canopies, external stairs and the like hang OFF the facade, so a
# guide measured from the exterior wall envelope alone lands on top of them and
# the dimension string reads through the balcony. When this is on, the guide
# base for each side is pushed out to whatever protrudes furthest there, and the
# three tier offsets are then measured from that -- so the tiers keep their
# spacing and simply start outside the obstruction. No fixed clearance distance
# is involved: the model's own geometry sets the base.
AVOID_PROTRUDING_ELEMENTS = True

# Categories scanned for those overhangs. Roofs are deliberately absent: a roof
# overhang is usually not what a floor plan dimensions against, and including it
# pushes every string out by the eave. Add BuiltInCategory.OST_Roofs here if the
# office wants roofs cleared too.
PROTRUDING_CATEGORIES = (
    BuiltInCategory.OST_Floors,
    BuiltInCategory.OST_StairsRailing,
    BuiltInCategory.OST_Stairs,
    BuiltInCategory.OST_Ramps,
    BuiltInCategory.OST_GenericModel,
    BuiltInCategory.OST_StructuralFraming,
)

ZERO_TOL_MM = 5
INTERSECT_TOL_MM = 50
MAX_SNAP_DIST_MM = 10000

# Marker written to a guide line's Comments so the tool can recognize it later.
# Exterior format: "AUTODIM_GUIDE|<axis>|<tier>|<side>".
# Interior format: "AUTODIM_IGUIDE|<axis>".
GUIDE_MARK = u"AUTODIM_GUIDE"
IGUIDE_MARK = u"AUTODIM_IGUIDE"

# Also drop a text note at each exterior opening with its sill/head height
# above the level (elevation data a plan dimension cannot show).
ANNOTATE_OPENING_HEIGHTS = True

# How far inside the wall the UK=<sill> note sits, in mm. Raise it if the note
# clashes with what is drawn just inside the opening.
OPENING_NOTE_OFFSET_MM = 400

# Unit the UK= value is written in -- "cm" to match the drawing units, "mm" for
# the old behaviour. The offset above stays in mm; it is a code distance, not a
# number anybody reads off the sheet.
OPENING_NOTE_UNITS = "cm"

# Paper text height of the UK= note, in mm. History: 2.0 -> 1.4 (30% smaller)
# -> 1.7 (20% bigger again, 1.68 rounded).
OPENING_NOTE_TEXT_MM = 1.7

# Click the interior guides into place instead of seeding two at the building
# centre: click drops a vertical one, Shift+click a horizontal one, in any
# order; right-click/Esc finishes. Set False for the old two-seed copy/move
# behaviour.
INTERACTIVE_INTERIOR_GUIDES = True

# Find exterior walls by flood-filling the building footprint instead of the
# old "is any wall further out?" overlap test, which dropped walls on steps,
# recesses and U-shaped notches. Set to False to fall back to the old test.
USE_FOOTPRINT_EXTERIOR_DETECTION = True

# Put the project's Length units in centimetres and make the AUTODIM dimension
# type follow the project units instead of carrying its own override, so the
# drawing and its dimensions always read in the same unit. Set False to leave
# whatever the model already has.
FORCE_CM_UNITS = True

# Rounding shown on a cm dimension: 0.1 keeps millimetre precision (352.5),
# 1.0 rounds to whole centimetres (353).
CM_ACCURACY = 0.1

# Witness line appearance on the AUTODIM dimension type. "Fixed to Dimension
# Line" makes every witness line the same length regardless of how far the
# element sits from the string, so the tiers read as clean parallel bands.
# WITNESS_LINE_LENGTH_MM is the part below the dimension line, EXTENSION the
# part sticking out above it.
WITNESS_LINE_FIXED_TO_DIM = True
WITNESS_LINE_LENGTH_MM = 10
WITNESS_LINE_EXTENSION_MM = 2
# Witness Line Control enum values. Revit does not document these; 1 is
# "Fixed to Dimension Line" and 0 is "Gap to Element" on every build tested.
WITNESS_LINE_FIXED_VALUE = 1
WITNESS_LINE_GAP_VALUE = 0

# Interior chains intentionally KEEP each wall's two faces, so the string reads
# room / wall thickness / room -- that thickness is wanted information here.
# (The exterior tiers still drop thickness slivers; that is a separate filter.)
FILTER_INTERIOR_THICKNESS = False

# An interior guide also measures the openings sitting close to it. Only walls
# running PARALLEL to the guide qualify: their openings' jambs are spread along
# the axis the chain measures, so they slot straight into the string (a wall the
# guide crosses has its jambs along the other axis and is left alone).
# Doors and plain wall openings are measured; WINDOWS ARE NEVER MEASURED here.
DIM_INTERIOR_OPENINGS = True
# How close the wall face may sit to the guide line, in model mm, for its
# openings to join the chain. ~50 cm covers a guide drawn just inside a room.
INTERIOR_OPENING_NEAR_MM = 500

# Interior chains follow each guide's own direction, so a guide rotated by hand
# dimensions along it. Crossed walls within this many degrees of square pull
# the chain exactly square to them (the most common such wall angle wins), so a
# guide rotated by eye still measures true distances, not oblique ones.
GUIDE_SNAP_DEG = 3.0
# Sine of the largest angle between a face normal and the chain that still
# counts as square. Revit only accepts parallel references in one straight
# chain, so anything beyond this is measured through a helper line instead.
PARALLEL_SIN_TOL = 1e-6
# An angled wall is measured where the guide crosses each of its faces, via a
# tiny detail line in Revit's <Invisible lines> style. Half its length, in mm.
HELPER_HALF_MM = 50
# Comments marker on those helper lines; the next run deletes them together
# with the old dimensions.
HELPER_MARK = u"AUTODIM_HELPER"

# Ask which dimension style to use at the start of every run. The type this
# tool actually places is duplicated from the style you pick and named
# "AUTODIM - <style>", so several styles can coexist in one model and the
# tool can still recognise (and clean up) its own dimensions by name.
# Set False to always use Revit's default linear dimension type.
PICK_DIM_STYLE = True

# Force this tool's witness-line and unit settings onto the style you picked.
# Off by default: if you went to the trouble of choosing a style, its own
# appearance wins. The fallback default style is always tuned regardless.
OVERRIDE_PICKED_STYLE_APPEARANCE = False

# Perp positions where the interior guides were auto-seeded (building center).
# A guide left untouched at its seed position is a template, not a request, so it
# is skipped when dimensioning. Drag-copying a seed leaves the original here and
# places the copy elsewhere -> only the copy gets dimensioned. Set on placement,
# read on dimensioning (same persistent engine).
_AD_INT_SEEDS = {"x": [], "y": []}

DEBUG = False


def mm_to_ft(mm):
    return mm / 304.8


def ft_to_mm(ft):
    return ft * 304.8


# --- Silent diagnostic log (writes to a file, never opens the output window) --
# ---------------------------------------------------------------------------
# Facade frames. The exterior rows are built in a "frame": the plan turned so
# one family of facades runs along local X/Y. Frame 0 is the plain plan, and
# with it active every helper below returns world X/Y unchanged -- so a square
# building is dimensioned exactly as before. A building with a rotated wing
# gets one extra frame per wall angle, each dimensioned parallel to its walls.
# ---------------------------------------------------------------------------
# Walls whose angles differ by less than this belong to the same frame.
FRAME_TOL_DEG = 0.05

_AD_FRAME = {"c": 1.0, "s": 0.0, "id": True, "key": u""}


def _frame_key(angle):
    if angle == 0.0:
        return u""
    return u"a{}".format(int(round(math.degrees(angle) * 100)))


def _set_frame(angle):
    _AD_FRAME["id"] = (angle == 0.0)
    _AD_FRAME["c"] = math.cos(angle)
    _AD_FRAME["s"] = math.sin(angle)
    _AD_FRAME["key"] = _frame_key(angle)


def _lx(p):
    if _AD_FRAME["id"]:
        return p.X
    return p.X * _AD_FRAME["c"] + p.Y * _AD_FRAME["s"]


def _ly(p):
    if _AD_FRAME["id"]:
        return p.Y
    return -p.X * _AD_FRAME["s"] + p.Y * _AD_FRAME["c"]


def _to_world(lx, ly, z):
    if _AD_FRAME["id"]:
        return XYZ(lx, ly, z)
    c = _AD_FRAME["c"]
    s = _AD_FRAME["s"]
    return XYZ(lx * c - ly * s, lx * s + ly * c, z)


# Stand-in for a reference Revit cannot be trusted with: a curtain wall's own
# faces are accepted when the dimension is made and then dropped, which cut the
# string short at the first curtain wall. Positions carrying it are measured
# through an invisible helper line at dimensioning time instead.
_NO_REF = object()


def _is_curtain(wall):
    try:
        return wall.CurtainGrid is not None
    except Exception:
        return False


def _type_name(elem):
    """Name of a type element. Plain ``.Name`` throws on ElementType
    subclasses (DimensionType, TextNoteType) under IronPython in some Revit
    builds -- which once left the style picker with nothing to offer -- so
    fall back to the Element property getter and then the name parameters."""
    try:
        return elem.Name
    except Exception:
        pass
    try:
        return Element.Name.GetValue(elem)
    except Exception:
        pass
    for bip in (BuiltInParameter.SYMBOL_NAME_PARAM,
                BuiltInParameter.ALL_MODEL_TYPE_NAME):
        try:
            prm = elem.get_Parameter(bip)
            v = prm.AsString() if prm is not None else None
            if v:
                return v
        except Exception:
            continue
    return None


def _seg_log_path():
    try:
        return os.path.join(os.environ.get("USERPROFILE", ""), "dev",
                            "autodim2_seg.log")
    except Exception:
        return None


def _seg_log_reset():
    p = _seg_log_path()
    if not p:
        return
    try:
        f = open(p, "w")
        f.close()
    except Exception:
        pass


def _seg_log(msg):
    p = _seg_log_path()
    if not p:
        return
    try:
        f = open(p, "a")
        try:
            f.write(msg + "\n")
        finally:
            f.close()
    except Exception:
        pass


# Separate log for guide PLACEMENT (the dimensioning log reset would wipe it).
def _glog_path():
    try:
        return os.path.join(os.environ.get("USERPROFILE", ""), "dev",
                            "autodim2_guides.log")
    except Exception:
        return None


def _glog_reset():
    p = _glog_path()
    if not p:
        return
    try:
        open(p, "w").close()
    except Exception:
        pass


def _glog(msg):
    p = _glog_path()
    if not p:
        return
    try:
        f = open(p, "a")
        try:
            f.write(msg + "\n")
        finally:
            f.close()
    except Exception:
        pass


def collect_grids_from_selection(selected_elements):
    """Collects grids from selected elements. Determines bubble side."""
    grids = []
    for g in selected_elements:
        if not isinstance(g, Grid):
            continue
        try:
            crv = g.Curve
            if not isinstance(crv, Line):
                continue
            d = crv.Direction.Normalize()
            p0 = crv.GetEndPoint(0)
            p1 = crv.GetEndPoint(1)
            if abs(d.Y) < 0.1:
                orientation = "horizontal"
                coord = (p0.Y + p1.Y) / 2.0
            elif abs(d.X) < 0.1:
                orientation = "vertical"
                coord = (p0.X + p1.X) / 2.0
            else:
                continue

            bubble_end = _get_bubble_end(g)

            grids.append({
                "element": g, "name": g.Name,
                "orientation": orientation, "coord_ft": coord,
                "p0": p0, "p1": p1,
                "bubble_end": bubble_end,
            })
        except Exception:
            continue
    return grids


def _get_bubble_end(grid):
    """Determines which end of the grid has the bubble."""
    try:
        b0 = grid.IsBubbleVisibleInView(DatumEnds.End0, view)
        b1 = grid.IsBubbleVisibleInView(DatumEnds.End1, view)
        if b1 and not b0:
            return "p1"
        return "p0"
    except Exception as ex:
        return "p0"


def collect_elements_from_selection(selected_elements):
    """Collects walls and columns from selected elements."""
    elements = []
    seen_ids = set()
    wall_cat_id = ElementId(BuiltInCategory.OST_Walls)
    str_col_cat_id = ElementId(BuiltInCategory.OST_StructuralColumns)
    col_cat_id = ElementId(BuiltInCategory.OST_Columns)

    for e in selected_elements:
        if isinstance(e, Grid):
            continue
        eid = e.Id.IntegerValue
        if eid in seen_ids:
            continue
        seen_ids.add(eid)

        try:
            cat_id = e.Category.Id if e.Category else None
        except Exception:
            continue

        if cat_id == wall_cat_id:
            info = _bbox(e, "Wall")
            if info:
                elements.append(info)
        elif cat_id == str_col_cat_id or cat_id == col_cat_id:
            if isinstance(e, FamilyInstance) and e.SuperComponent is not None:
                continue
            info = _bbox(e, "Column")
            if info:
                elements.append(info)
    return elements


def collect_walls_in_view():
    """Collect all visible walls for the optional interior dimension pass."""
    walls = []
    try:
        visible_walls = FilteredElementCollector(doc, view.Id).OfClass(Wall).ToElements()
    except Exception:
        visible_walls = []

    for wall in visible_walls:
        info = _bbox(wall, "Wall")
        if info:
            walls.append(info)
    return walls


def _bbox(elem, cat):
    try:
        bb = elem.get_BoundingBox(view) or elem.get_BoundingBox(None)
        if not bb:
            return None
        w = abs(bb.Max.X - bb.Min.X)
        d = abs(bb.Max.Y - bb.Min.Y)
        if ft_to_mm(w) < 50 or ft_to_mm(d) < 50:
            return None
        return {
            "element": elem, "category": cat,
            "min_x": bb.Min.X, "max_x": bb.Max.X,
            "min_y": bb.Min.Y, "max_y": bb.Max.Y,
            "cx": (bb.Min.X + bb.Max.X) / 2.0,
            "cy": (bb.Min.Y + bb.Max.Y) / 2.0,
            "w_ft": w, "d_ft": d,
        }
    except Exception:
        return None


def get_faces(elem, axis):
    """Gets face references of an element."""
    is_family = isinstance(elem, FamilyInstance)

    # --- Walls: use HostObjectUtils for exact exterior/interior face refs ---
    if isinstance(elem, Wall):
        try:
            # wall.Orientation is the exterior face normal.
            # Only dimension walls whose faces are perpendicular to this axis —
            # same filter the old geometry code applied via abs(n.X) > 0.9.
            orientation = elem.Orientation
            if axis == "x" and abs(_lx(orientation)) < 0.7:
                return None, None, None, None  # wall runs E-W, irrelevant for X axis
            if axis == "y" and abs(_ly(orientation)) < 0.7:
                return None, None, None, None  # wall runs N-S, irrelevant for Y axis

            ext_refs = list(HostObjectUtils.GetSideFaces(elem, ShellLayerType.Exterior))
            int_refs = list(HostObjectUtils.GetSideFaces(elem, ShellLayerType.Interior))
            if not ext_refs or not int_refs:
                if DEBUG:
                    output.print_md(u"   ⚠ HostObjectUtils returned no refs (id={})".format(
                        elem.Id.IntegerValue))
                return None, None, None, None

            ext_ref = ext_refs[0]
            int_ref = int_refs[0]

            if not _AD_FRAME["id"]:
                # Rotated frame: a world bbox means nothing here, so read the
                # two face planes themselves.
                cs = []
                for r in (ext_ref, int_ref):
                    f = elem.GetGeometryObjectFromReference(r)
                    if not isinstance(f, PlanarFace):
                        return None, None, None, None
                    cs.append((r, _lx(f.Origin) if axis == "x" else _ly(f.Origin)))
                cs.sort(key=lambda it: it[1])
                return cs[0][0], cs[1][0], cs[0][1], cs[1][1]

            # use bbox for coordinates — reliable for axis-aligned walls,
            # no geometry traversal needed
            bb = elem.get_BoundingBox(view) or elem.get_BoundingBox(None)
            if bb is None:
                return None, None, None, None

            if axis == "x":
                lo_c, hi_c = bb.Min.X, bb.Max.X
                # orientation.X > 0 means exterior is on the +X (hi) side
                if orientation.X > 0:
                    lo_ref, hi_ref = int_ref, ext_ref
                else:
                    lo_ref, hi_ref = ext_ref, int_ref
            else:
                lo_c, hi_c = bb.Min.Y, bb.Max.Y
                if orientation.Y > 0:
                    lo_ref, hi_ref = int_ref, ext_ref
                else:
                    lo_ref, hi_ref = ext_ref, int_ref

            if DEBUG:
                output.print_md(u"   🔍 get_faces wall axis={}: lo={:.0f}mm hi={:.0f}mm (id={})".format(
                    axis, ft_to_mm(lo_c), ft_to_mm(hi_c), elem.Id.IntegerValue))
            return lo_ref, hi_ref, lo_c, hi_c

        except Exception as ex:
            if DEBUG:
                output.print_md(u"   ⚠ HostObjectUtils failed: {} (id={})".format(
                    str(ex), elem.Id.IntegerValue))
            return None, None, None, None

    # --- Family instances (columns): use GetInstanceGeometry, no string hacking ---
    # opt.View omitted intentionally — plan-cut geometry returns null References
    opt = Options()
    opt.ComputeReferences = True
    opt.IncludeNonVisibleObjects = False
    geo = elem.get_Geometry(opt)
    if not geo:
        if DEBUG:
            output.print_md(u"   ⚠ get_faces: no geometry (id={})".format(elem.Id.IntegerValue))
        return None, None, None, None

    faces = []

    for item in geo:
        try:
            if isinstance(item, GeometryInstance) and is_family:
                # GetInstanceGeometry() returns world-space geometry with
                # instance-scoped references — no stable-string hacking needed
                inst_geo = item.GetInstanceGeometry()
                if not inst_geo:
                    continue
                for inst_item in inst_geo:
                    if not isinstance(inst_item, Solid) or inst_item.Faces.Size == 0:
                        continue
                    for face in inst_item.Faces:
                        if not isinstance(face, PlanarFace):
                            continue
                        ref = face.Reference
                        if ref is None:
                            continue
                        n = face.FaceNormal
                        if abs(n.Z) > 0.9:
                            continue
                        if axis == "x" and abs(_lx(n)) > 0.9:
                            faces.append((ref, _lx(face.Origin)))
                        elif axis == "y" and abs(_ly(n)) > 0.9:
                            faces.append((ref, _ly(face.Origin)))

            elif isinstance(item, Solid) and item.Faces.Size > 0:
                for face in item.Faces:
                    if not isinstance(face, PlanarFace):
                        continue
                    ref = face.Reference
                    if ref is None:
                        continue
                    n = face.FaceNormal
                    if axis == "x" and abs(_lx(n)) > 0.9:
                        faces.append((ref, _lx(face.Origin)))
                    elif axis == "y" and abs(_ly(n)) > 0.9:
                        faces.append((ref, _ly(face.Origin)))
        except Exception as ex:
            if DEBUG:
                output.print_md(u"   ⚠ scan error: {}".format(str(ex)))
            continue

    if DEBUG:
        output.print_md(u"   🔍 get_faces axis={}: {} faces, family={} (id={})".format(
            axis, len(faces), is_family, elem.Id.IntegerValue))

    if len(faces) < 2:
        if DEBUG:
            _dump_normals(geo, is_family)
        return None, None, None, None

    faces.sort(key=lambda x: x[1])
    if DEBUG:
        output.print_md(u"   📏 lo={:.0f}mm, hi={:.0f}mm".format(
            ft_to_mm(faces[0][1]), ft_to_mm(faces[-1][1])))
    return faces[0][0], faces[-1][0], faces[0][1], faces[-1][1]




def _dump_normals(geo, is_family):
    """Dumps all normals for debugging when issues occur."""
    all_n = []
    for item in geo:
        try:
            if isinstance(item, GeometryInstance) and is_family:
                xf = item.Transform
                for si in item.GetSymbolGeometry():
                    if isinstance(si, Solid):
                        for f in si.Faces:
                            if isinstance(f, PlanarFace):
                                wn = xf.OfVector(f.FaceNormal)
                                all_n.append(u"({:.2f},{:.2f},{:.2f})".format(wn.X, wn.Y, wn.Z))
            elif isinstance(item, Solid):
                for f in item.Faces:
                    if isinstance(f, PlanarFace):
                        all_n.append(u"({:.2f},{:.2f},{:.2f})".format(
                            f.FaceNormal.X, f.FaceNormal.Y, f.FaceNormal.Z))
        except Exception:
            pass
    output.print_md(u"   🧊 Normals: {}".format(u", ".join(all_n[:12])))


def get_grid_ref(grid):
    try:
        opt = Options()
        opt.ComputeReferences = True
        opt.IncludeNonVisibleObjects = True
        opt.View = view
        geo = grid.get_Geometry(opt)
        if geo:
            for item in geo:
                if isinstance(item, Line) and item.Reference:
                    return item.Reference
        crv = grid.Curve
        if crv and crv.Reference:
            return crv.Reference
    except Exception:
        pass
    return None


def make_dim(refs, p0, p1, label=""):
    if len(refs) < 2:
        return None
    ra = ReferenceArray()
    for r in refs:
        ra.Append(r)
    try:
        ln = Line.CreateBound(p0, p1)
        if DEBUG:
            d = ln.Direction.Normalize()
            output.print_md(
                u"   📐 make_dim [{}]: {} refs, line ({:.0f},{:.0f})->({:.0f},{:.0f}), dir=({:.2f},{:.2f})".format(
                    label, len(refs),
                    ft_to_mm(p0.X), ft_to_mm(p0.Y),
                    ft_to_mm(p1.X), ft_to_mm(p1.Y),
                    d.X, d.Y))
        dim = doc.Create.NewDimension(view, ln, ra)
        # Tag with the AUTODIM dimension type so a later run can find and delete
        # its own dimensions (accumulation cleanup).
        if dim is not None and _AD_DIM_TYPE_ID:
            try:
                dim.ChangeTypeId(_AD_DIM_TYPE_ID)
            except Exception:
                pass
        if DEBUG and dim:
            output.print_md(u"   ✅ Dimension created (id={})".format(dim.Id.IntegerValue))
        return dim
    except Exception as e:
        if DEBUG:
            output.print_md(u"   ❌ make_dim ERROR [{}]: **{}**".format(label, str(e)))
        return None


def _displace_small_texts(dim):
    """Move the labels of segments too narrow to hold their own text.

    Pushing them all the same way along the dimension line only works for a
    lone narrow segment: a RUN of them (thin walls, a jamb next to a jog) all
    shift by the same amount and land on top of each other. So offset
    PERPENDICULAR to the line instead, alternating side and stepping a row
    further out every two, which keeps each label over its own segment and lets
    Revit draw the leader. Row height and the width threshold both scale with
    the view, so this holds at any plot scale."""
    try:
        scale = view.Scale
    except Exception:
        scale = 100

    # Roughly the model-space width/height of one line of dimension text.
    text_width_mm = 5.0 * scale
    row_mm = 3.5 * scale

    try:
        crv = dim.Curve
        if not crv or not isinstance(crv, Line):
            return
        direction = crv.Direction.Normalize()
    except Exception:
        return
    # In-plane normal of the dimension line.
    perp = XYZ(-direction.Y, direction.X, 0.0)

    def _shift(target, run_index):
        """Offset one label off the line; returns True if it was moved."""
        try:
            if not target.IsTextPositionAdjustable():
                return False
            tp = target.TextPosition
            if tp is None:
                return False
            side = 1.0 if (run_index % 2 == 0) else -1.0
            level = (run_index // 2) + 1
            off = mm_to_ft(row_mm * level) * side
            target.TextPosition = XYZ(tp.X + perp.X * off,
                                      tp.Y + perp.Y * off,
                                      tp.Z)
            return True
        except Exception:
            return False

    try:
        segs = list(dim.Segments)
        if segs and len(segs) > 0:
            run = 0
            for seg in segs:
                try:
                    val = seg.Value
                    if val is None:
                        run = 0
                        continue
                    if ft_to_mm(val) >= text_width_mm:
                        run = 0          # wide enough: breaks the crowded run
                        continue
                    if _shift(seg, run):
                        run += 1
                except Exception:
                    continue
            return
    except Exception:
        pass

    try:
        val = dim.Value
        if val is None:
            return
        if ft_to_mm(val) >= text_width_mm:
            return
        _shift(dim, 0)
    except Exception:
        pass


def _opening_half_width(elem):
    """Returns half the opening width in feet."""
    for name in ("Width", "Rough Width", "Ширина"):
        try:
            p = elem.LookupParameter(name)
            if p and p.AsDouble() > 0:
                return p.AsDouble() / 2.0
        except Exception:
            pass
    return mm_to_ft(450)


def _get_opening_refs_geometry(elem, run_axis):
    """
    Geometry fallback: returns face refs from the opening whose normals
    are aligned with run_axis. No opt.View so references are stable.
    """
    opt = Options()
    opt.ComputeReferences = True
    geo = elem.get_Geometry(opt)
    if not geo:
        return []
    refs = []
    for item in geo:
        if not isinstance(item, GeometryInstance):
            continue
        inst_geo = item.GetInstanceGeometry()
        if not inst_geo:
            continue
        for inst_item in inst_geo:
            if not isinstance(inst_item, Solid) or inst_item.Faces.Size == 0:
                continue
            for face in inst_item.Faces:
                if not isinstance(face, PlanarFace):
                    continue
                ref = face.Reference
                if ref is None:
                    continue
                n = face.FaceNormal
                if abs(n.Z) > 0.9:
                    continue
                if run_axis == "y" and abs(_ly(n)) > 0.7:
                    refs.append((ref, _ly(face.Origin)))
                elif run_axis == "x" and abs(_lx(n)) > 0.7:
                    refs.append((ref, _lx(face.Origin)))
    if len(refs) >= 2:
        refs.sort(key=lambda x: x[1])
        return [refs[0], refs[-1]]
    return refs


_HOSTED_OPENINGS_CACHE = None


def _reset_hosted_openings_cache():
    global _HOSTED_OPENINGS_CACHE
    _HOSTED_OPENINGS_CACHE = None


def _hosted_openings_map():
    """Wall element id -> list of hosted door/window FamilyInstances.

    Built from each opening's own ``Host`` property rather than
    ``wall.GetDependentElements()``. The Revit API docs call
    GetDependentElements best-effort/incomplete, and in practice it misses
    openings hosted on walls that live inside a Group (e.g. a repeated
    apartment unit) -- Host still resolves correctly there.
    """
    global _HOSTED_OPENINGS_CACHE
    if _HOSTED_OPENINGS_CACHE is not None:
        return _HOSTED_OPENINGS_CACHE
    result = {}
    for cat in (BuiltInCategory.OST_Doors, BuiltInCategory.OST_Windows):
        try:
            insts = FilteredElementCollector(doc, view.Id).OfCategory(cat) \
                .WhereElementIsNotElementType().ToElements()
        except Exception:
            continue
        for elem in insts:
            if not isinstance(elem, FamilyInstance):
                continue
            try:
                host = elem.Host
            except Exception:
                host = None
            if host is None:
                continue
            result.setdefault(host.Id.IntegerValue, []).append(elem)
    _HOSTED_OPENINGS_CACHE = result
    return result


def _category_id(elem):
    """BuiltInCategory integer of an element, or None."""
    try:
        return elem.Category.Id.IntegerValue
    except Exception:
        return None


def _is_door_like(elem):
    """True for a door or a plain wall opening, False for a window.

    The interior chain measures these but deliberately skips windows: a window
    is a facade item and already has its own exterior tier.
    """
    cid = _category_id(elem)
    if cid is None:
        return False
    # ElementId(BuiltInCategory) rather than int(): casting the enum directly is
    # not reliable across IronPython / Revit builds.
    for bic in (BuiltInCategory.OST_Doors,
                BuiltInCategory.OST_SWallRectOpening):
        try:
            if cid == ElementId(bic).IntegerValue:
                return True
        except Exception:
            continue
    return False


_WALL_OPENINGS_CACHE = None


def _reset_wall_openings_cache():
    global _WALL_OPENINGS_CACHE
    _WALL_OPENINGS_CACHE = None


def _wall_openings_map():
    """Wall element id -> list of plain rectangular wall openings (no family).

    Kept apart from _hosted_openings_map so the exterior tiers keep measuring
    exactly what they measured before; only the interior chain reads this.
    """
    global _WALL_OPENINGS_CACHE
    if _WALL_OPENINGS_CACHE is not None:
        return _WALL_OPENINGS_CACHE
    result = {}
    try:
        elems = FilteredElementCollector(doc, view.Id) \
            .OfCategory(BuiltInCategory.OST_SWallRectOpening) \
            .WhereElementIsNotElementType().ToElements()
    except Exception:
        elems = []
    for elem in elems:
        try:
            host = elem.Host
        except Exception:
            host = None
        if host is None:
            continue
        result.setdefault(host.Id.IntegerValue, []).append(elem)
    _WALL_OPENINGS_CACHE = result
    return result


def _plain_solid_face_refs(elem, run_axis):
    """(ref, coord) for the two outermost faces of an element's own solids whose
    normals run along run_axis. Used for wall openings, whose geometry is a bare
    Solid rather than the GeometryInstance a family produces."""
    opt = Options()
    opt.ComputeReferences = True
    try:
        geo = elem.get_Geometry(opt)
    except Exception:
        geo = None
    if not geo:
        return []
    refs = []
    stack = [item for item in geo]
    while stack:
        item = stack.pop()
        if isinstance(item, GeometryInstance):
            try:
                inst_geo = item.GetInstanceGeometry()
            except Exception:
                inst_geo = None
            if inst_geo:
                for sub in inst_geo:
                    stack.append(sub)
            continue
        if not isinstance(item, Solid) or item.Faces.Size == 0:
            continue
        for face in item.Faces:
            if not isinstance(face, PlanarFace):
                continue
            ref = face.Reference
            if ref is None:
                continue
            n = face.FaceNormal
            if abs(n.Z) > 0.9:
                continue
            if run_axis == "x" and abs(n.X) > 0.7:
                refs.append((ref, face.Origin.X))
            elif run_axis == "y" and abs(n.Y) > 0.7:
                refs.append((ref, face.Origin.Y))
    if len(refs) >= 2:
        refs.sort(key=lambda item: item[1])
        return [refs[0], refs[-1]]
    return []


def _wall_opening_face_refs(wall, run_axis):
    """(ref, coord) jamb references of the plain wall openings cut into wall."""
    results = []
    for elem in _wall_openings_map().get(wall.Id.IntegerValue, []):
        pair = _plain_solid_face_refs(elem, run_axis)
        if len(pair) >= 2:
            results.extend(pair)
    return results


def _collect_opening_face_refs(wall, run_axis, doors_only=False):
    """
    Returns (ref, coord) for Left/Right jamb references of every hosted
    door/window.  Primary: FamilyInstanceReferenceType.Left/Right.
    Fallback: geometry traversal without opt.View.

    With doors_only the windows are dropped (see _is_door_like).
    """
    results = []
    dep_elems = _hosted_openings_map().get(wall.Id.IntegerValue, [])

    for elem in dep_elems:
        if doors_only and not _is_door_like(elem):
            continue
        try:
            loc = elem.Location
            pt = loc.Point if hasattr(loc, "Point") else loc.Curve.Evaluate(0.5, True)
        except Exception:
            continue

        half_w = _opening_half_width(elem)
        pair = []  # [(ref, coord), ...]

        # Primary: FamilyInstanceReferenceType Left/Right
        for ref_type, sign in ((FamilyInstanceReferenceType.Left, -1.0),
                                (FamilyInstanceReferenceType.Right, 1.0)):
            try:
                refs_list = list(elem.GetReferences(ref_type))
                if refs_list:
                    coord = (_ly(pt) if run_axis == "y" else _lx(pt)) + sign * half_w
                    pair.append((refs_list[0], coord))
            except Exception:
                pass

        # Fallback: geometry traversal
        if len(pair) < 2:
            geo_refs = _get_opening_refs_geometry(elem, run_axis)
            pair = geo_refs  # already (ref, coord) tuples

        for item in pair:
            results.append(item)

    if DEBUG and results:
        output.print_md(u"   🚪 openings on wall {}: {} refs".format(
            wall.Id.IntegerValue, len(results)))
    return results


def _get_wall_end_edge_refs(wall, orient, run_axis):
    """
    Returns (ref, coord) for vertical edge references on the exterior face of wall.
    opt.View is intentionally omitted — plan-cut geometry returns null References
    on end-cap faces; element-level geometry gives stable references.
    """
    opt = Options()
    opt.ComputeReferences = True
    # no opt.View — critical: view-scoped geometry breaks end-cap face References
    geo = wall.get_Geometry(opt)
    if not geo:
        return []

    edges = []
    for item in geo:
        if not isinstance(item, Solid) or item.Faces.Size == 0:
            continue
        for face in item.Faces:
            if not isinstance(face, PlanarFace):
                continue
            n = face.FaceNormal
            if n.DotProduct(orient) < 0.85:
                continue  # only the exterior face
            try:
                loops = list(face.EdgeLoops)
            except Exception:
                loops = []
            # The exterior face has an outer boundary loop (the wall's real ends)
            # plus one inner loop per window/door hole. The hole's jamb edges
            # would duplicate the opening references (collected separately) and
            # produce a doubled dimension at each opening -- "one for the wall and
            # one for the window". Keep only the outer loop (widest span along the
            # run axis); inner loops are always narrower.
            outer = None
            outer_span = -1.0
            for loop in loops:
                lo = hi = None
                for edge in loop:
                    c = edge.AsCurve()
                    if c is None:
                        continue
                    for k in (0, 1):
                        p = c.GetEndPoint(k)
                        v = _ly(p) if run_axis == "y" else _lx(p)
                        if lo is None or v < lo:
                            lo = v
                        if hi is None or v > hi:
                            hi = v
                if lo is not None and (hi - lo) > outer_span:
                    outer_span = hi - lo
                    outer = loop
            if outer is None:
                continue
            try:
                for edge in outer:
                    curve = edge.AsCurve()
                    if curve is None:
                        continue
                    ref = edge.Reference
                    if ref is None:
                        continue
                    ep0 = curve.GetEndPoint(0)
                    ep1 = curve.GetEndPoint(1)
                    d = (ep1 - ep0).Normalize()
                    if abs(d.Z) < 0.7:
                        continue  # skip horizontal (top/bottom) edges
                    coord = _ly(ep0) if run_axis == "y" else _lx(ep0)
                    edges.append((ref, coord))
            except Exception:
                pass
    return edges


def _opening_sill_head_mm(elem):
    """(sill_mm, head_mm) above the level for a hosted window/door, or None."""
    try:
        ps = elem.get_Parameter(BuiltInParameter.INSTANCE_SILL_HEIGHT_PARAM)
        ph = elem.get_Parameter(BuiltInParameter.INSTANCE_HEAD_HEIGHT_PARAM)
        sill = ps.AsDouble() if ps else None
        head = ph.AsDouble() if ph else None
        if sill is None and head is None:
            return None
        s_mm = int(round(ft_to_mm(sill))) if sill is not None else None
        h_mm = int(round(ft_to_mm(head))) if head is not None else None
        return (s_mm, h_mm)
    except Exception:
        return None


def _opening_note_text(s_mm):
    """The UK= value, in the same unit as the drawing (see OPENING_NOTE_UNITS).
    Trailing '.0' is dropped so a round value stays short."""
    if OPENING_NOTE_UNITS == "cm":
        v = s_mm / 10.0
        if abs(v - round(v)) < 0.05:
            return u"{}".format(int(round(v)))
        return u"{:.1f}".format(v)
    return u"{}".format(s_mm)


def _opening_note_type_id():
    """A small text type for opening-height notes, duplicated from the default
    once and reused. Falls back to the default type."""
    default_id = None
    try:
        default_id = doc.GetDefaultElementTypeId(ElementTypeGroup.TextNoteType)
    except Exception:
        default_id = None
    if default_id is None or default_id == ElementId.InvalidElementId:
        return None
    # The size is in the type name, so changing OPENING_NOTE_TEXT_MM makes a new
    # type rather than silently leaving the old one at the old size.
    name = u"AUTODIM_OPENING_{}mm".format(OPENING_NOTE_TEXT_MM)
    try:
        for t in FilteredElementCollector(doc).OfClass(TextNoteType):
            try:
                if _type_name(t) == name:
                    return t.Id
            except Exception:
                continue
        base = doc.GetElement(default_id)
        dup = base.Duplicate(name)
        p = dup.get_Parameter(BuiltInParameter.TEXT_SIZE)
        if p is not None and not p.IsReadOnly:
            p.Set(mm_to_ft(OPENING_NOTE_TEXT_MM))
        return dup.Id
    except Exception:
        return default_id


# The dimension type used for every AutoDimension dimension, so a later run can
# find and delete its own dimensions without touching the user's or grid dims.
AUTODIM_DIM_TYPE_NAME = u"AUTODIM"
_AD_DIM_TYPE_ID = None

# Dimension style the user picked this session, kept across the modeless window
# by the persistent engine. None -> fall back to Revit's default linear type.
_AD_BASE_TYPE_ID = None
_AD_BASE_TYPE_NAME = None


def _ensure_cm_project_units():
    """Switch the project's Length units to centimetres. Needs an open
    transaction. Returns True when the units are cm afterwards."""
    if not (FORCE_CM_UNITS and _UNITS_API):
        return False
    try:
        units = doc.GetUnits()
        fo = units.GetFormatOptions(SpecTypeId.Length)
        if fo.GetUnitTypeId() == UnitTypeId.Centimeters:
            _glog(u"project length units already cm")
            return True
        # SetUnitTypeId is rejected while the options still say "use default".
        fo.UseDefault = False
        fo.SetUnitTypeId(UnitTypeId.Centimeters)
        try:
            fo.Accuracy = CM_ACCURACY
        except Exception:
            pass
        units.SetFormatOptions(SpecTypeId.Length, fo)
        doc.SetUnits(units)
        _glog(u"project length units set to cm (accuracy {})".format(
            CM_ACCURACY))
        return True
    except Exception as e:
        _glog(u"could not set project units to cm: {}".format(e))
        return False


def _use_project_units(dtype):
    """Clear any unit override on the dimension type so it displays in the
    project's Length units (cm, after _ensure_cm_project_units)."""
    if not (FORCE_CM_UNITS and _UNITS_API) or dtype is None:
        return
    try:
        fo = dtype.GetUnitsFormatOptions()
        if fo is not None and fo.UseDefault:
            return
        fo = FormatOptions()
        fo.UseDefault = True
        dtype.SetUnitsFormatOptions(fo)
        _glog(u"AUTODIM dimension type now follows project units")
    except Exception as e:
        _glog(u"could not reset dimension type units: {}".format(e))


def _set_type_param(elem, bip_name, value):
    """Set a parameter by BuiltInParameter name, tolerating an API version that
    does not expose it. Returns True when the value was written."""
    try:
        bip = getattr(BuiltInParameter, bip_name, None)
        if bip is None:
            return False
        p = elem.get_Parameter(bip)
        if p is None or p.IsReadOnly:
            return False
        p.Set(value)
        return True
    except Exception:
        return False


def _apply_witness_line_settings(dtype):
    """Force the AUTODIM type's witness lines to a fixed length below the string
    plus a short extension above it, so all tiers read as parallel bands."""
    if dtype is None:
        return
    _use_project_units(dtype)
    if WITNESS_LINE_FIXED_TO_DIM:
        # "Fixed to Dimension Line" is the second entry of the Witness Line
        # Control dropdown, but the underlying int is not documented. Set it,
        # read the label back, and keep whichever value Revit reports as fixed.
        #
        # The label test only works on an English Revit. On a localized one
        # ("קבוע לקו המידה") no candidate reads as fixed, and probing must NOT
        # be allowed to leave the type on the last value tried -- that is
        # WITNESS_LINE_GAP_TO_ELEMENT, the exact opposite of what was asked for.
        # So: probe, and if nothing self-identified, settle on the documented
        # fixed value rather than on wherever the loop happened to stop.
        chosen = None
        label = None
        confirmed = False
        for candidate in (WITNESS_LINE_FIXED_VALUE, WITNESS_LINE_GAP_VALUE):
            if not _set_type_param(dtype, "WITNESS_LINE_CONTROL", candidate):
                continue
            chosen = candidate
            try:
                label = dtype.get_Parameter(
                    BuiltInParameter.WITNESS_LINE_CONTROL).AsValueString()
            except Exception:
                label = None
            if label and u"fixed" in label.lower():
                confirmed = True
                break
        if not confirmed:
            if _set_type_param(dtype, "WITNESS_LINE_CONTROL",
                               WITNESS_LINE_FIXED_VALUE):
                chosen = WITNESS_LINE_FIXED_VALUE
            try:
                label = dtype.get_Parameter(
                    BuiltInParameter.WITNESS_LINE_CONTROL).AsValueString()
            except Exception:
                label = None
        _glog(u"witness line control = {} ({}) confirmed={}".format(
            chosen, label, confirmed))
    ok_len = _set_type_param(dtype, "WITNESS_LINE_LENGTH",
                             mm_to_ft(WITNESS_LINE_LENGTH_MM))
    ok_ext = _set_type_param(dtype, "WITNESS_LINE_EXTENSION",
                             mm_to_ft(WITNESS_LINE_EXTENSION_MM))
    _glog(u"witness line length {}mm set={} / extension {}mm set={}".format(
        WITNESS_LINE_LENGTH_MM, ok_len, WITNESS_LINE_EXTENSION_MM, ok_ext))


def _autodim_type_name(base_name):
    """Name of the type this tool places. Derived from the picked style so two
    styles can live in one model, and still prefixed AUTODIM so
    _delete_previous_autodim's startswith test keeps finding all of them."""
    if not base_name:
        return AUTODIM_DIM_TYPE_NAME
    return u"{} - {}".format(AUTODIM_DIM_TYPE_NAME, base_name)


# Dimension styles that cannot measure a wall face, so they are never offered.
# Matched by the STRING of DimensionType.StyleType. The test is a blacklist on
# purpose: an unrecognised style name is kept and offered rather than silently
# swallowing the whole list, which is exactly how the picker first went missing.
NON_LINEAR_DIM_STYLES = (
    u"Angular", u"Radial", u"Diameter", u"ArcLength",
    u"SpotElevation", u"SpotCoordinate", u"SpotSlope",
)


def _dim_type_by_name(name):
    """Find a DimensionType by exact name, scanning ElementType broadly rather
    than OfClass(DimensionType) -- the two do not always agree, which is how a
    type can exist for Duplicate's name check yet be missed by the scan."""
    try:
        for t in FilteredElementCollector(doc).OfClass(DimensionType):
            try:
                if _type_name(t) == name:
                    return t
            except Exception:
                continue
    except Exception:
        pass
    try:
        for t in FilteredElementCollector(doc).WhereElementIsElementType():
            if not isinstance(t, DimensionType):
                continue
            try:
                if _type_name(t) == name:
                    return t
            except Exception:
                continue
    except Exception:
        pass
    return None


def _linear_dim_types():
    """(name, DimensionType) for every dimension style that can measure a wall
    face, sorted by name. This tool's own AUTODIM types are left out -- picking
    one would duplicate a duplicate."""
    found = []
    try:
        types = list(FilteredElementCollector(doc).OfClass(DimensionType))
    except Exception as e:
        _glog(u"dimension type collector FAILED: {}".format(e))
        return found
    _glog(u"dimension types in model: {}".format(len(types)))
    for t in types:
        try:
            name = _type_name(t)
            if name is None:
                raise ValueError(u"no readable name")
        except Exception as e:
            _glog(u"  <unnamed type> skipped: {}".format(e))
            continue
        if not name:
            continue
        style = u"?"
        try:
            style = u"{}".format(t.StyleType)
        except Exception:
            style = u"?"
        if name.startswith(AUTODIM_DIM_TYPE_NAME):
            _glog(u"  '{}' [{}] skipped (our own type)".format(name, style))
            continue
        if style in NON_LINEAR_DIM_STYLES:
            _glog(u"  '{}' [{}] skipped (not linear)".format(name, style))
            continue
        _glog(u"  '{}' [{}] offered".format(name, style))
        found.append((name, t))
    found.sort(key=lambda item: item[0].lower())
    return found


def pick_dim_style():
    """Ask which dimension style to build the dimensions from. Remembers the
    last pick as the default. Must run OUTSIDE a transaction.

    Returns True when a style is set (or the picker is switched off), False when
    the user cancelled -- in which case the run should stop."""
    global _AD_BASE_TYPE_ID, _AD_BASE_TYPE_NAME
    if not PICK_DIM_STYLE:
        return True
    styles = _linear_dim_types()
    if not styles:
        # Say so out loud. Falling through silently is indistinguishable from
        # the picker never having been wired up at all.
        _glog(u"no dimension styles found, using the default type")
        forms.alert(u"No dimension styles were found in this model, so the "
                    u"default type will be used.", title=__title__)
        return True
    names = [name for name, unused_t in styles]
    # SelectFromList has no "preselect" option, so the last pick is floated to
    # the top of the list instead -- it is right under the cursor next run.
    if _AD_BASE_TYPE_NAME in names:
        names.remove(_AD_BASE_TYPE_NAME)
        names.insert(0, _AD_BASE_TYPE_NAME)
    try:
        chosen = forms.SelectFromList.show(
            names,
            title=u"AutoDimension 2 - dimension style",
            button_name=u"Use this style",
            multiselect=False)
    except Exception as e:
        _glog(u"style picker FAILED ({}), using the default type".format(e))
        forms.alert(u"The dimension style picker could not open:\n{}\n\n"
                    u"The default type will be used.".format(e),
                    title=__title__)
        return True
    if not chosen:
        _glog(u"style pick cancelled")
        return False
    for name, t in styles:
        if name == chosen:
            _AD_BASE_TYPE_ID = t.Id
            _AD_BASE_TYPE_NAME = name
            _glog(u"dimension style picked: {}".format(name))
            return True
    return False


def _autodim_dim_type_id():
    """Id of the type this tool places: a duplicate of the picked style (or of
    the default linear type when nothing was picked), so its appearance matches.
    Falls back to None.

    A picked style is copied AS IS -- the witness-line and unit overrides are
    only forced on when OVERRIDE_PICKED_STYLE_APPEARANCE is set, since the point
    of choosing a style is to get that style's look.
    """
    base = None
    if _AD_BASE_TYPE_ID is not None:
        try:
            base = doc.GetElement(_AD_BASE_TYPE_ID)
        except Exception:
            base = None
    picked = base is not None
    base_name = None
    if picked:
        try:
            base_name = _type_name(base)
        except Exception:
            base_name = None
    want = _autodim_type_name(base_name)
    tune = (not picked) or OVERRIDE_PICKED_STYLE_APPEARANCE

    # Reuse the derived type from an earlier run if it is still there.
    try:
        for t in FilteredElementCollector(doc).OfClass(DimensionType):
            try:
                if _type_name(t) == want:
                    if tune:
                        _apply_witness_line_settings(t)
                    return t.Id
            except Exception:
                continue
    except Exception:
        pass

    if base is None:
        try:
            bid = doc.GetDefaultElementTypeId(
                ElementTypeGroup.LinearDimensionType)
            if bid and bid != ElementId.InvalidElementId:
                base = doc.GetElement(bid)
        except Exception:
            base = None
    if base is None:
        try:
            for t in FilteredElementCollector(doc).OfClass(DimensionType):
                base = t
                break
        except Exception:
            base = None
    if base is None:
        return None
    try:
        dup = base.Duplicate(want)
        if tune:
            _apply_witness_line_settings(dup)
        _glog(u"dimension type '{}' created (tuned={})".format(want, tune))
        return dup.Id
    except Exception as e:
        _glog(u"could not create dimension type '{}': {}".format(want, e))

    # Duplicate refuses a name already in use, yet the scan above did not find
    # it -- Revit checks the name across dimension types the OfClass collector
    # does not always hand back. Look it up by name the other way round, and
    # only if that fails too take a numbered name so the run still produces
    # dimensions instead of silently making none.
    existing = _dim_type_by_name(want)
    if existing is not None:
        _glog(u"reusing existing dimension type '{}' (id {})".format(
            want, existing.Id.IntegerValue))
        if tune:
            _apply_witness_line_settings(existing)
        return existing.Id
    for n in range(2, 20):
        alt = u"{} {}".format(want, n)
        try:
            dup = base.Duplicate(alt)
        except Exception:
            continue
        if tune:
            _apply_witness_line_settings(dup)
        _glog(u"dimension type '{}' created instead".format(alt))
        return dup.Id
    _glog(u"no dimension type could be created for '{}'".format(want))
    return None


def _delete_previous_autodim():
    """Remove this tool's dimensions and opening-height notes so successive runs
    do not stack overlapping strings. A dimension is removed ONLY when its type
    name starts with AUTODIM, the tag make_dim puts on everything it places.
    Every other dimension is kept, because it may have been placed by hand. That
    includes untagged ones from very old runs: delete those manually once."""
    try:
        for d in list(FilteredElementCollector(doc, view.Id)
                      .OfClass(Dimension).ToElements()):
            try:
                is_autodim = False
                try:
                    is_autodim = (_type_name(d.DimensionType) or u"").startswith(
                        AUTODIM_DIM_TYPE_NAME)
                except Exception:
                    is_autodim = False
                if is_autodim:
                    doc.Delete(d.Id)
            except Exception:
                continue
    except Exception:
        pass
    try:
        for tn in list(FilteredElementCollector(doc, view.Id)
                       .OfClass(TextNote).ToElements()):
            try:
                tt = doc.GetElement(tn.GetTypeId())
                if tt is not None and (_type_name(tt) or u"").startswith(u"AUTODIM"):
                    doc.Delete(tn.Id)
            except Exception:
                continue
    except Exception:
        pass
    # Helper lines of angled-wall chains; their dimensions were removed above.
    for ce in _collect_model_lines():
        try:
            if _get_comment(ce) == HELPER_MARK:
                doc.Delete(ce.Id)
        except Exception:
            continue


def annotate_opening_heights(all_elems, ext_wall_ids):
    """Place a small text note just inside each exterior opening showing its
    sill/head height above the level -- elevation data a plan dimension cannot
    express. The note is offset off the wall toward the interior so it does not
    sit on the wall or the dimension tiers."""
    type_id = _opening_note_type_id()
    if type_id is None:
        return 0

    ext_elems = [ei for ei in all_elems
                 if ei["element"].Id.IntegerValue in ext_wall_ids]
    if not ext_elems:
        return 0
    bcx = (min(e["min_x"] for e in ext_elems) + max(e["max_x"] for e in ext_elems)) / 2.0
    bcy = (min(e["min_y"] for e in ext_elems) + max(e["max_y"] for e in ext_elems)) / 2.0

    # Just clear of the wall, toward the interior. The exterior tiers sit on the
    # OTHER side of the wall, so this never has to clear them -- what used to
    # drop the note onto a dimension string was the offset SIGN, handled below.
    inward = mm_to_ft(OPENING_NOTE_OFFSET_MM)
    created = 0
    seen = set()
    for ei in all_elems:
        wall = ei["element"]
        if ei["element"].Id.IntegerValue not in ext_wall_ids:
            continue
        if not isinstance(wall, Wall):
            continue
        try:
            orient = wall.Orientation  # gives the axis, not a trustworthy sign
        except Exception:
            orient = None
        for elem in _hosted_openings_map().get(wall.Id.IntegerValue, []):
            key = elem.Id.IntegerValue
            if key in seen:
                continue
            seen.add(key)
            sh = _opening_sill_head_mm(elem)
            if sh is None:
                continue
            try:
                loc = elem.Location
                pt = loc.Point if hasattr(loc, "Point") \
                    else loc.Curve.Evaluate(0.5, True)
            except Exception:
                continue
            # Nudge the note off the wall, toward the building interior. The
            # axis comes from wall.Orientation, but the SIGN is derived from
            # the wall's position relative to the building's overall center --
            # Wall.Orientation's sign is unreliable for walls that live inside
            # a mirrored Group (e.g. a repeated apartment unit).
            if orient is not None:
                sign_x = 1.0 if ei["cx"] >= bcx else -1.0
                sign_y = 1.0 if ei["cy"] >= bcy else -1.0
                ox = abs(orient.X) * sign_x
                oy = abs(orient.Y) * sign_y
                pt = XYZ(pt.X - ox * inward, pt.Y - oy * inward, pt.Z)
            s_mm, h_mm = sh
            if s_mm is None:
                continue
            txt = u"UK={}".format(_opening_note_text(s_mm))
            try:
                TextNote.Create(doc, view.Id, pt, txt, type_id)
                created += 1
            except Exception:
                continue
    if DEBUG:
        output.print_md(u"🔺 opening-height notes: {}".format(created))
    return created


def dim_wall_with_openings(ei, dims_to_adjust):
    """
    Creates a dimension line along the wall showing hosted door/window positions.
    Placed on the exterior side of the wall, offset by OFFSET_1_MM.
    """
    wall = ei["element"]
    if not isinstance(wall, Wall):
        return 0

    try:
        orient = wall.Orientation
    except Exception:
        return 0

    if abs(orient.X) > 0.7:
        run_axis = "y"
    elif abs(orient.Y) > 0.7:
        run_axis = "x"
    else:
        return 0

    opening_refs = _collect_opening_face_refs(wall, run_axis)
    if not opening_refs:
        return 0  # no openings on this wall

    end_edge_refs = _get_wall_end_edge_refs(wall, orient, run_axis)

    combined = opening_refs + end_edge_refs
    combined.sort(key=lambda x: x[1])

    tol = mm_to_ft(1)
    deduped = [combined[0]]
    for ref, coord in combined[1:]:
        if abs(coord - deduped[-1][1]) > tol:
            deduped.append((ref, coord))

    if len(deduped) < 2:
        return 0

    refs   = [r for r, _ in deduped]
    c_lo   = deduped[0][1]
    c_hi   = deduped[-1][1]
    off    = mm_to_ft(OFFSET_1_MM)

    if run_axis == "y":
        perp = (ei["max_x"] + off) if orient.X > 0 else (ei["min_x"] - off)
        p0 = XYZ(perp, c_lo, 0)
        p1 = XYZ(perp, c_hi, 0)
    else:
        perp = (ei["max_y"] + off) if orient.Y > 0 else (ei["min_y"] - off)
        p0 = XYZ(c_lo, perp, 0)
        p1 = XYZ(c_hi, perp, 0)

    if DEBUG:
        output.print_md(u"🚪 along-wall {}: {} refs, run={}, perp={:.0f}mm".format(
            wall.Id.IntegerValue, len(deduped), run_axis, ft_to_mm(perp)))

    dim = make_dim(refs, p0, p1, "along-wall-{}".format(wall.Id.IntegerValue))
    if dim:
        dims_to_adjust.append(dim)
        return 1
    return 0


def _pick_reference_points(prompt):
    """Pick multiple points; Revit Finish ends this selection phase."""
    try:
        point_refs = uidoc.Selection.PickObjects(
            ObjectType.PointOnElement,
            prompt
        )
        points = []
        for point_ref in point_refs:
            point = point_ref.GlobalPoint
            if point is not None:
                points.append(point)
        return points
    except Exception as ex:
        # Cancel/Escape cancels the current phase. Finish returns the
        # selected references from PickObjects. Do not hide a real API error.
        try:
            output.print_md(u"⚠ Point selection cancelled or failed: {}".format(
                str(ex)))
        except Exception:
            pass
        return []


def _dot2(a, b):
    return a.X * b.X + a.Y * b.Y


def _cross2(a, b):
    return a.X * b.Y - a.Y * b.X


def _unit2(v):
    """Plan (XY) unit vector of v, or None for a zero / vertical vector."""
    length = math.sqrt(v.X * v.X + v.Y * v.Y)
    if length < 1e-9:
        return None
    return XYZ(v.X / length, v.Y / length, 0)


def _wall_line(wall):
    """The wall's straight location line, or None (curved / no location)."""
    try:
        crv = wall.Location.Curve
    except Exception:
        return None
    if not isinstance(crv, Line):
        return None
    return crv


def _wall_side_faces(wall):
    """[(ref, origin, plan_normal)] for the wall's exterior and interior side
    faces, read from the real face geometry so angled walls are exact.
    Empty when either face is missing or not planar."""
    out = []
    for side in (ShellLayerType.Exterior, ShellLayerType.Interior):
        try:
            refs = list(HostObjectUtils.GetSideFaces(wall, side))
        except Exception:
            refs = []
        if not refs:
            return []
        ref = refs[0]
        try:
            face = wall.GetGeometryObjectFromReference(ref)
        except Exception:
            face = None
        if not isinstance(face, PlanarFace):
            return []
        n = _unit2(face.FaceNormal)
        if n is None:
            return []
        out.append((ref, face.Origin, n))
    return out


def _in_guide_range(t, seg_len, tol):
    return seg_len is None or (-tol <= t <= seg_len + tol)


def _guide_crossings(origin, d, seg_len, wall_infos, tol):
    """Walls the guide line  origin + t*d  runs ACROSS (not along).

    Returns [(wall, plan_orient, [(ref, face_normal, t_face), x2])], where
    t_face is the distance along the guide to where it meets that face's plane.
    Any wall angle is handled -- the faces are intersected exactly."""
    found = []
    for ei in wall_infos:
        wall = ei["element"]
        if not isinstance(wall, Wall):
            continue
        try:
            ln = _wall_line(wall)
            orient = _unit2(wall.Orientation)
            if ln is None or orient is None:
                continue
            # A wall running mostly along the guide is not crossed by it (its
            # openings may still be measured, see _nearby_opening_pairs).
            if abs(_dot2(orient, d)) < 0.7:
                continue
            a = ln.GetEndPoint(0)
            b = ln.GetEndPoint(1)
            w = _unit2(b - a)
            if w is None:
                continue
            length = math.sqrt((b.X - a.X) ** 2 + (b.Y - a.Y) ** 2)
            denom = _cross2(d, w)
            if abs(denom) < 1e-9:
                continue
            ao = a - origin
            t_c = _cross2(ao, w) / denom       # along the guide
            s_c = _cross2(ao, d) / denom       # along the wall
            if s_c < -tol or s_c > length + tol:
                continue
            if not _in_guide_range(t_c, seg_len, tol):
                continue
            faces = [] if _is_curtain(wall) else _wall_side_faces(wall)
            if len(faces) < 2:
                # Curtain walls (and walls whose faces cannot be read) have no
                # reference Revit keeps: take their two sides from the location
                # line +/- half the width, measured through helper lines.
                try:
                    half = max(wall.Width, 0.0) / 2.0
                except Exception:
                    half = 0.0
                faces = [(_NO_REF, XYZ(a.X + orient.X * half, a.Y + orient.Y * half, 0), orient),
                         (_NO_REF, XYZ(a.X - orient.X * half, a.Y - orient.Y * half, 0),
                          orient.Negate())]
            pts = []
            for ref, fo, fn in faces:
                dn = _dot2(d, fn)
                if abs(dn) < 1e-6:
                    pts = []
                    break
                pts.append((ref, fn, _dot2(fo - origin, fn) / dn))
            if len(pts) == 2:
                found.append((wall, orient, pts))
        except Exception:
            continue
    return found


def _invisible_line_style():
    """GraphicsStyle of Revit's built-in <Invisible lines>, or None."""
    try:
        cat = doc.Settings.Categories.get_Item(BuiltInCategory.OST_Lines)
        target = int(BuiltInCategory.OST_InvisibleLines)
        for sub in cat.SubCategories:
            if sub.Id.IntegerValue == target:
                return sub.GetGraphicsStyle(GraphicsStyleType.Projection)
    except Exception:
        pass
    return None


def _create_helper_line(pt, n_perp, elev, style):
    """Tiny invisible detail line square to the chain at pt, so the chain can
    measure an angled face exactly where the guide crosses it (Revit only puts
    references parallel to each other into one straight chain). Tagged
    HELPER_MARK in Comments; the next run removes it with the old dimensions."""
    h = mm_to_ft(HELPER_HALF_MM)
    p0 = XYZ(pt.X - n_perp.X * h, pt.Y - n_perp.Y * h, elev)
    p1 = XYZ(pt.X + n_perp.X * h, pt.Y + n_perp.Y * h, elev)
    try:
        mc = doc.Create.NewDetailCurve(view, Line.CreateBound(p0, p1))
    except Exception as e:
        _seg_log(u"  helper line FAILED at ({},{}): {}".format(
            int(round(ft_to_mm(pt.X))), int(round(ft_to_mm(pt.Y))), str(e)))
        return None
    if style is not None:
        try:
            mc.LineStyle = style
        except Exception:
            pass
    try:
        p = mc.get_Parameter(BuiltInParameter.ALL_MODEL_INSTANCE_COMMENTS)
        if p is not None and not p.IsReadOnly:
            p.Set(HELPER_MARK)
    except Exception:
        pass
    return mc


def _solid_faces_along_dir(elem, origin, d):
    """(ref, t) for the two outermost planar faces of elem whose normals are
    exactly along d (t = distance along d from origin). Walks GeometryInstances
    too, so it serves both door families and plain wall openings."""
    opt = Options()
    opt.ComputeReferences = True
    try:
        geo = elem.get_Geometry(opt)
    except Exception:
        geo = None
    if not geo:
        return []
    refs = []
    stack = [item for item in geo]
    while stack:
        item = stack.pop()
        if isinstance(item, GeometryInstance):
            try:
                inst_geo = item.GetInstanceGeometry()
            except Exception:
                inst_geo = None
            if inst_geo:
                for sub in inst_geo:
                    stack.append(sub)
            continue
        if not isinstance(item, Solid) or item.Faces.Size == 0:
            continue
        for face in item.Faces:
            if not isinstance(face, PlanarFace):
                continue
            ref = face.Reference
            if ref is None:
                continue
            n = _unit2(face.FaceNormal)
            if n is None or abs(_cross2(n, d)) > PARALLEL_SIN_TOL:
                continue
            refs.append((ref, _dot2(face.Origin - origin, d)))
    if len(refs) >= 2:
        refs.sort(key=lambda item: item[1])
        return [refs[0], refs[-1]]
    return []


def _door_jambs_along_dir(elem, origin, d):
    """(ref, t) Left/Right jamb references of a door, t along d from origin.
    Falls back to the family geometry when the references are missing."""
    try:
        loc = elem.Location
        pt = loc.Point if hasattr(loc, "Point") else loc.Curve.Evaluate(0.5, True)
    except Exception:
        return []
    c = _dot2(pt - origin, d)
    half_w = _opening_half_width(elem)
    pair = []
    for ref_type, sign in ((FamilyInstanceReferenceType.Left, -1.0),
                           (FamilyInstanceReferenceType.Right, 1.0)):
        try:
            refs_list = list(elem.GetReferences(ref_type))
            if refs_list:
                pair.append((refs_list[0], c + sign * half_w))
        except Exception:
            pass
    if len(pair) < 2:
        pair = _solid_faces_along_dir(elem, origin, d)
    return pair


def _nearby_opening_pairs(origin, d, seg_len, wall_infos, tol):
    """(ref, t) jambs of doors / plain wall openings in walls running ALONG the
    guide and within INTERIOR_OPENING_NEAR_MM of it, so the chain measures them
    too. A wall the guide crosses is already handled by its two faces.

    The wall must be exactly parallel to the guide: a jamb that is even
    slightly off square would make Revit reject the whole chain. Windows are
    never measured here."""
    if not DIM_INTERIOR_OPENINGS:
        return []
    near_tol = mm_to_ft(INTERIOR_OPENING_NEAR_MM)
    n_perp = XYZ(-d.Y, d.X, 0)
    out = []
    for ei in wall_infos:
        wall = ei["element"]
        if not isinstance(wall, Wall):
            continue
        try:
            orient = _unit2(wall.Orientation)
            if orient is None or abs(_dot2(orient, d)) > PARALLEL_SIN_TOL:
                continue
            faces = _wall_side_faces(wall)
            if len(faces) == 2:
                s0 = _dot2(faces[0][1] - origin, n_perp)
                s1 = _dot2(faces[1][1] - origin, n_perp)
                gap = 0.0 if s0 * s1 <= 0 else min(abs(s0), abs(s1))
            else:
                ln = _wall_line(wall)
                if ln is None:
                    continue
                mid = ln.Evaluate(0.5, True)
                gap = max(abs(_dot2(mid - origin, n_perp)) - wall.Width / 2.0, 0.0)
            if gap > near_tol:
                continue
            pairs = []
            for elem in _hosted_openings_map().get(wall.Id.IntegerValue, []):
                if _is_door_like(elem):
                    pairs.extend(_door_jambs_along_dir(elem, origin, d))
            for elem in _wall_openings_map().get(wall.Id.IntegerValue, []):
                pairs.extend(_solid_faces_along_dir(elem, origin, d))
            pairs = [p for p in pairs if _in_guide_range(p[1], seg_len, tol)]
            if not pairs:
                continue
            out.extend(pairs)
            _seg_log(u"  int opening wall {} gap_mm={} refs={}".format(
                wall.Id.IntegerValue, int(round(ft_to_mm(gap))), len(pairs)))
        except Exception:
            continue
    return out


# Interior guides that produced no dimension this run: [(label, reason)].
_AD_INT_SKIPPED = []


def _int_skip(label, reason):
    _AD_INT_SKIPPED.append((label, reason))
    _seg_log(u"  int {} SKIPPED: {}".format(label, reason))


def _interior_chain(origin, d, seg_len, wall_infos, dims_to_adjust, label, elev):
    """Dimension every wall face crossed by one interior guide.

    The guide is the line  origin + t*d , limited to 0 <= t <= seg_len (None =
    unbounded). d may point in any plan direction, so a rotated guide makes a
    chain in its own direction. Faces square to the chain are referenced
    directly; an angled wall is measured where the guide crosses its faces,
    through an invisible helper line (see _create_helper_line)."""
    tol = mm_to_ft(INTERSECT_TOL_MM)
    d = _unit2(d)
    if d is None:
        return 0

    crossings = _guide_crossings(origin, d, seg_len, wall_infos, tol)

    # Turn the chain square to the walls it crosses: a guide rotated by eye is
    # never exact. Among the crossed walls within GUIDE_SNAP_DEG of the guide,
    # the wall angle shared by the most of them wins; on a tie, the one whose
    # wall sits nearest the middle of the guide.
    snap_sin = math.sin(math.radians(GUIDE_SNAP_DEG))
    t_mid = seg_len / 2.0 if seg_len is not None else 0.0
    groups = []   # [orient, count, distance of nearest member from t_mid]
    for unused_w, o, pts in crossings:
        if abs(_cross2(o, d)) > snap_sin:
            continue
        o = o if _dot2(o, d) > 0 else o.Negate()
        dist = abs((pts[0][2] + pts[1][2]) / 2.0 - t_mid)
        for grp in groups:
            if abs(_cross2(grp[0], o)) <= PARALLEL_SIN_TOL:
                grp[1] += 1
                grp[2] = min(grp[2], dist)
                break
        else:
            groups.append([o, 1, dist])
    if groups:
        groups.sort(key=lambda grp: (-grp[1], grp[2]))
        target = groups[0][0]
        if abs(_cross2(target, d)) > 1e-12:
            d = target
            crossings = _guide_crossings(origin, d, seg_len, wall_infos, tol)

    runs = _split_runs(crossings, d)
    if len(runs) <= 1:
        return _build_chain(origin, d, seg_len, crossings, wall_infos,
                            dims_to_adjust, label, elev)

    # The guide passes from one wall angle into another (e.g. from the square
    # part of the building into a rotated wing). One straight dimension cannot
    # be square to both, so each stretch gets its own chain, square to its own
    # walls, centred on the stretch of guide it came from.
    created = 0
    for k, (fam, run) in enumerate(runs):
        sub = u"{}.{}".format(label, k + 1)
        ts = [t for unused_w, unused_o, pts in run for unused_r, unused_n, t in pts]
        centre = origin.Add(d.Multiply((min(ts) + max(ts)) / 2.0))
        run_infos = [{"element": w} for w, unused_o, unused_p in run]
        rc = _guide_crossings(centre, fam, None, run_infos, tol)
        if not rc:
            _int_skip(sub, u"its walls are not crossed square to them")
            continue
        us = [t for unused_w, unused_o, pts in rc for unused_r, unused_n, t in pts]
        start = centre.Add(fam.Multiply(min(us)))
        length = max(us) - min(us)
        rc = _guide_crossings(start, fam, length, run_infos, tol)
        _seg_log(u"  int {} split: {} wall(s) dir=({:.4f},{:.4f})".format(
            sub, len(run), fam.X, fam.Y))
        created += _build_chain(start, fam, length, rc, wall_infos,
                                dims_to_adjust, sub, elev)
    return created


def _split_runs(crossings, d):
    """Group the crossed walls, in order along the guide, into stretches that
    share one wall angle: [(chain direction, [crossing, ...])].

    A lone wall at a different angle inside a stretch (one slanted wall in a
    square run) does not start a stretch of its own: it joins its neighbours
    and is measured through a helper line. Only a stretch of two or more walls
    at a new angle turns the chain."""
    def _mid(c):
        return (c[2][0][2] + c[2][1][2]) / 2.0

    runs = []
    for c in sorted(crossings, key=_mid):
        o = c[1] if _dot2(c[1], d) > 0 else c[1].Negate()
        if runs and abs(_cross2(runs[-1][0], o)) <= PARALLEL_SIN_TOL:
            runs[-1][1].append(c)
        else:
            runs.append([o, [c]])
    changed = True
    while changed and len(runs) > 1:
        changed = False
        for i, run in enumerate(runs):
            if len(run[1]) != 1:
                continue
            if 0 < i < len(runs) - 1 and \
                    abs(_cross2(runs[i - 1][0], runs[i + 1][0])) <= PARALLEL_SIN_TOL:
                runs[i - 1][1].extend(run[1] + runs[i + 1][1])
                del runs[i:i + 2]
            elif i > 0:
                runs[i - 1][1].extend(run[1])
                del runs[i]
            else:
                runs[i + 1][1][:0] = run[1]
                del runs[i]
            changed = True
            break
    return [(o, cs) for o, cs in runs]


def _build_chain(origin, d, seg_len, crossings, wall_infos, dims_to_adjust,
                 label, elev):
    """One straight dimension along  origin + t*d  through the given crossed
    walls, plus the nearby openings (see _interior_chain)."""
    tol = mm_to_ft(INTERSECT_TOL_MM)
    n_perp = XYZ(-d.Y, d.X, 0)

    # (t, ref or None, is_helper, owner wall id). ref None = needs a helper
    # line at t. Owner is None for opening jambs.
    items = []
    for wall, unused_o, pts in crossings:
        for ref, fn, t in pts:
            if ref is not _NO_REF and abs(_cross2(fn, d)) <= PARALLEL_SIN_TOL:
                items.append((t, ref, False, wall.Id.IntegerValue))
            else:
                items.append((t, None, True, wall.Id.IntegerValue))
    for ref, t in _nearby_opening_pairs(origin, d, seg_len, wall_infos, tol):
        items.append((t, ref, False, None))

    if len(items) < 2:
        _int_skip(label, u"crosses fewer than two wall faces")
        return 0

    # Merge near-coincident positions (e.g. two walls meeting at a T-junction)
    # so the chain never has a 0-length segment; a real face wins over a
    # helper. Kept below the thinnest real wall so a wall's own two faces are
    # never merged.
    items.sort(key=lambda item: item[0])
    dedup_tolerance = mm_to_ft(50)
    deduped = []
    for item in items:
        if deduped and abs(item[0] - deduped[-1][0]) <= dedup_tolerance:
            if deduped[-1][2] and not item[2]:
                deduped[-1] = item
            continue
        deduped.append(item)
    if len(deduped) < 2:
        _int_skip(label, u"crosses fewer than two wall faces")
        return 0
    owners = set(it[3] for it in deduped)
    if len(deduped) == 2 and len(owners) == 1 and None not in owners:
        # Only one wall's own two faces: a lone thickness says nothing useful.
        _int_skip(label, u"only measures one wall's thickness")
        return 0

    style = _invisible_line_style() if any(it[2] for it in deduped) else None
    helpers = []
    pairs = []
    for t, ref, is_helper, unused_owner in deduped:
        if is_helper:
            pt = origin.Add(d.Multiply(t))
            mc = _create_helper_line(pt, n_perp, elev, style)
            if mc is None:
                continue
            helpers.append(mc)
            ref = mc.GeometryCurve.Reference
        pairs.append((ref, t))

    n_before = len(pairs)
    if FILTER_INTERIOR_THICKNESS and crossings:
        ttol = _max_wall_thickness(
            [{"element": w} for w, unused_o, unused_p in crossings]) * 1.1
        pairs = _drop_thickness_refs(pairs, ttol)

    dim = None
    if len(pairs) >= 2:
        low = pairs[0][1]
        high = pairs[-1][1]
        _seg_log(u"  int dim {} dir=({:.4f},{:.4f}) faces={}->{} angled={} "
                 u"low_mm={} high_mm={}".format(
                     label, d.X, d.Y, n_before, len(pairs), len(helpers),
                     int(round(ft_to_mm(low))), int(round(ft_to_mm(high)))))
        a = origin.Add(d.Multiply(low))
        b = origin.Add(d.Multiply(high))
        dim = make_dim([ref for ref, unused_t in pairs],
                       XYZ(a.X, a.Y, 0), XYZ(b.X, b.Y, 0),
                       u"interior-{}".format(label))
    if dim:
        dims_to_adjust.append(dim)
        return 1
    _seg_log(u"  int dim {} FAILED ({} refs)".format(label, len(pairs)))
    _int_skip(label, u"Revit refused the chain")
    for mc in helpers:
        try:
            doc.Delete(mc.Id)
        except Exception:
            pass
    return 0


def _interior_dimension_at_point(point, axis, wall_infos, dims_to_adjust, index):
    """Dimension every wall face crossed by one user-selected reference line
    (horizontal for axis "x", vertical for "y") through point."""
    if axis == "x":
        origin, d = XYZ(0, point.Y, 0), XYZ(1, 0, 0)
    else:
        origin, d = XYZ(point.X, 0, 0), XYZ(0, 1, 0)
    return _interior_chain(origin, d, None, wall_infos, dims_to_adjust,
                           u"{}-{}".format(axis, index), _level_elevation())


def make_interior_dimensions(horizontal_points, vertical_points, wall_infos, dims_to_adjust):
    """Create one dimension chain for every selected horizontal/vertical point."""
    created = 0
    for index, point in enumerate(horizontal_points):
        created += _interior_dimension_at_point(point, "x", wall_infos, dims_to_adjust, index + 1)
    for index, point in enumerate(vertical_points):
        created += _interior_dimension_at_point(point, "y", wall_infos, dims_to_adjust, index + 1)
    return created


def create_interior_phase(points, axis, wall_infos, failure_handler):
    """Create and commit one interior direction immediately after Enter."""
    dims_to_adjust = []
    transaction = Transaction(doc, u"Interior {} dimensions".format(axis))
    options = transaction.GetFailureHandlingOptions()
    options.SetFailuresPreprocessor(failure_handler)
    transaction.SetFailureHandlingOptions(options)
    transaction.Start()
    try:
        created = make_interior_dimensions(
            points if axis == "x" else [],
            points if axis == "y" else [],
            wall_infos,
            dims_to_adjust,
        )
        doc.Regenerate()
        for dim in dims_to_adjust:
            _displace_small_texts(dim)
        transaction.Commit()
        return created
    except Exception:
        transaction.RollBack()
        raise


def _find_exterior_face_refs(all_elems, axis):
    """
    Returns (ref, coord) pairs for faces that are on the exterior building
    envelope along the given axis.

    A face is exterior if no other wall extends further outward (in that axis
    direction) while sharing at least MIN_OVERLAP of perpendicular extent.
    This filters out core/interior walls that are sandwiched between outer walls.
    """
    MIN_OVERLAP = mm_to_ft(300)

    walls = []
    for ei in all_elems:
        if not isinstance(ei["element"], Wall):
            continue
        try:
            orient = ei["element"].Orientation
            if axis == "x" and abs(_lx(orient)) < 0.7:
                continue
            if axis == "y" and abs(_ly(orient)) < 0.7:
                continue
        except Exception:
            continue

        if _is_curtain(ei["element"]):
            ref_lo = ref_hi = _NO_REF
            if axis == "x":
                c_lo, c_hi = ei["min_x"], ei["max_x"]
            else:
                c_lo, c_hi = ei["min_y"], ei["max_y"]
        else:
            ref_lo, ref_hi, c_lo, c_hi = get_faces(ei["element"], axis)
            if ref_lo is None:
                continue

        if axis == "x":
            perp_lo, perp_hi = ei["min_y"], ei["max_y"]
        else:
            perp_lo, perp_hi = ei["min_x"], ei["max_x"]

        walls.append({
            "ref_lo": ref_lo, "ref_hi": ref_hi,
            "c_lo": c_lo, "c_hi": c_hi,
            "center": (c_lo + c_hi) / 2.0,
            "perp_lo": perp_lo, "perp_hi": perp_hi,
        })

    faces = []
    for w in walls:
        lo_blocked = any(
            o is not w
            and o["center"] < w["center"]
            and min(w["perp_hi"], o["perp_hi"]) - max(w["perp_lo"], o["perp_lo"]) >= MIN_OVERLAP
            for o in walls
        )
        hi_blocked = any(
            o is not w
            and o["center"] > w["center"]
            and min(w["perp_hi"], o["perp_hi"]) - max(w["perp_lo"], o["perp_lo"]) >= MIN_OVERLAP
            for o in walls
        )
        if not lo_blocked:
            faces.append((w["ref_lo"], w["c_lo"]))
        if not hi_blocked:
            faces.append((w["ref_hi"], w["c_hi"]))

    if DEBUG:
        output.print_md(u"🔍 exterior-detect axis={}: {}/{} wall faces kept".format(
            axis, len(faces), len(walls) * 2))
    return faces


def _wall_thickness_ft(elem):
    """Wall thickness in feet, or None."""
    try:
        w = elem.Width
        if w and w > 0:
            return w
    except Exception:
        pass
    try:
        w = elem.WallType.Width
        if w and w > 0:
            return w
    except Exception:
        pass
    return None


def _angled_wall_band(wall):
    """(start, unit dir, unit normal, length, half width) of a straight wall
    that is NOT square to the plan axes, else None. Square walls keep using
    their bounding box, which is exact for them."""
    ln = _wall_line(wall)
    if ln is None:
        return None
    w = _unit2(ln.Direction)
    if w is None:
        return None
    if min(abs(w.X), abs(w.Y)) < math.sin(math.radians(FRAME_TOL_DEG)):
        return None
    try:
        half = max(wall.Width, 0.0) / 2.0
    except Exception:
        half = 0.0
    a = ln.GetEndPoint(0)
    b = ln.GetEndPoint(1)
    length = math.sqrt((b.X - a.X) ** 2 + (b.Y - a.Y) ** 2)
    return a, w, XYZ(-w.Y, w.X, 0), length, half


def _compute_exterior_wall_ids_footprint(all_elems):
    """Exterior walls = the walls on the boundary of the building FOOTPRINT.

    The old test ("is any wall further out sharing perpendicular overlap?")
    only holds for a rectangular box. On an L-shape, a step or a U-shaped
    notch, genuinely exterior walls sit between other walls and were dropped,
    so their openings never reached tier 1 and their facade never broke tier 2.

    Instead, rasterize the plan, flood-fill the empty space inward from
    outside the bounding box, and keep every wall that touches space reachable
    from outside. That is a footprint-boundary test, so it handles any
    footprint shape. The grid step is derived from the thinnest wall present
    (never a hardcoded distance) so no wall can be thinner than a cell and
    leak the fill through itself.

    Returns None when the model is too degenerate to rasterize, so the caller
    can fall back to the old heuristic.
    """
    walls = []
    for ei in all_elems:
        if not isinstance(ei["element"], Wall):
            continue
        walls.append(ei)
    if not walls:
        return None

    # Cell size: half the thinnest wall, so every wall spans >= 2 cells and
    # stays watertight against the flood fill.
    thin = None
    for ei in walls:
        t = _wall_thickness_ft(ei["element"])
        if t is None:
            continue
        if thin is None or t < thin:
            thin = t
    if thin is None or thin <= 0:
        return None
    step = thin / 2.0

    min_x = min(ei["min_x"] for ei in walls)
    max_x = max(ei["max_x"] for ei in walls)
    min_y = min(ei["min_y"] for ei in walls)
    max_y = max(ei["max_y"] for ei in walls)

    # One empty ring around the model so the fill always has a seed outside.
    min_x -= step
    max_x += step
    min_y -= step
    max_y += step

    nx = int(math.ceil((max_x - min_x) / step)) + 1
    ny = int(math.ceil((max_y - min_y) / step)) + 1
    # Guard against a pathological model turning this into a huge raster.
    if nx < 3 or ny < 3 or nx * ny > 4000000:
        return None

    # solid[i][j] = a wall occupies this cell.
    solid = [[False] * ny for _ in range(nx)]
    cells_of = {}
    for ei in walls:
        wid = ei["element"].Id.IntegerValue
        band = _angled_wall_band(ei["element"])
        if band is not None:
            # An angled wall's bounding box is a fat rectangle that buries the
            # walls behind it (a 22 m wall at 7 degrees -> a 2.7 m wide box),
            # so mark only the cells under its real, rotated footprint.
            a, w, n, length, half = band
            half = max(half, step)   # >= 2 cells thick: no diagonal leaks
            own = set()
            ds = step / 2.0
            ns = int(math.ceil(length / ds)) + 1
            nt = max(2, int(math.ceil(2.0 * half / ds)) + 1)
            for k in range(ns + 1):
                sv = min(length, k * ds)
                for m in range(nt):
                    tv = -half + 2.0 * half * m / (nt - 1)
                    x = a.X + w.X * sv + n.X * tv
                    y = a.Y + w.Y * sv + n.Y * tv
                    i = int(math.floor((x - min_x) / step))
                    j = int(math.floor((y - min_y) / step))
                    if 0 <= i < nx and 0 <= j < ny:
                        own.add((i, j))
            for (i, j) in own:
                solid[i][j] = True
            cells_of.setdefault(wid, []).extend(list(own))
            continue
        i0 = int(math.floor((ei["min_x"] - min_x) / step))
        i1 = int(math.ceil((ei["max_x"] - min_x) / step))
        j0 = int(math.floor((ei["min_y"] - min_y) / step))
        j1 = int(math.ceil((ei["max_y"] - min_y) / step))
        i0 = max(0, i0)
        j0 = max(0, j0)
        i1 = min(nx - 1, i1)
        j1 = min(ny - 1, j1)
        own = []
        for i in range(i0, i1 + 1):
            row = solid[i]
            for j in range(j0, j1 + 1):
                row[j] = True
                own.append((i, j))
        cells_of.setdefault(wid, []).extend(own)

    # Flood fill the open space from the corner (guaranteed empty by the ring).
    outside = [[False] * ny for _ in range(nx)]
    stack = [(0, 0)]
    outside[0][0] = True
    while stack:
        i, j = stack.pop()
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            ni = i + di
            nj = j + dj
            if ni < 0 or nj < 0 or ni >= nx or nj >= ny:
                continue
            if outside[ni][nj] or solid[ni][nj]:
                continue
            outside[ni][nj] = True
            stack.append((ni, nj))

    # A wall is exterior when any of its cells touches outside-reachable space.
    ext_ids = set()
    for wid, cells in cells_of.items():
        for (i, j) in cells:
            hit = False
            for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                ni = i + di
                nj = j + dj
                if ni < 0 or nj < 0 or ni >= nx or nj >= ny:
                    continue
                if outside[ni][nj]:
                    hit = True
                    break
            if hit:
                ext_ids.add(wid)
                break

    return ext_ids or None


def _compute_exterior_wall_ids(all_elems):
    """
    Returns a set of wall element IDs that have at least one exterior face
    (checked against both axes).  Used to exclude core/interior walls from
    the opening-dimension pass.
    """
    if USE_FOOTPRINT_EXTERIOR_DETECTION:
        ids = _compute_exterior_wall_ids_footprint(all_elems)
        if ids:
            return ids
        _glog(u"footprint exterior detection unavailable -- using overlap test")

    MIN_OVERLAP = mm_to_ft(300)
    ext_ids = set()

    for axis in ("x", "y"):
        walls = []
        for ei in all_elems:
            if not isinstance(ei["element"], Wall):
                continue
            try:
                orient = ei["element"].Orientation
                if axis == "x" and abs(orient.X) < 0.7:
                    continue
                if axis == "y" and abs(orient.Y) < 0.7:
                    continue
            except Exception:
                continue
            if axis == "x":
                center = (ei["min_x"] + ei["max_x"]) / 2.0
                perp_lo, perp_hi = ei["min_y"], ei["max_y"]
            else:
                center = (ei["min_y"] + ei["max_y"]) / 2.0
                perp_lo, perp_hi = ei["min_x"], ei["max_x"]
            walls.append({
                "id": ei["element"].Id.IntegerValue,
                "center": center, "perp_lo": perp_lo, "perp_hi": perp_hi,
            })

        for w in walls:
            lo_blocked = any(
                o is not w and o["center"] < w["center"]
                and min(w["perp_hi"], o["perp_hi"]) - max(w["perp_lo"], o["perp_lo"]) >= MIN_OVERLAP
                for o in walls
            )
            hi_blocked = any(
                o is not w and o["center"] > w["center"]
                and min(w["perp_hi"], o["perp_hi"]) - max(w["perp_lo"], o["perp_lo"]) >= MIN_OVERLAP
                for o in walls
            )
            if not lo_blocked or not hi_blocked:
                ext_ids.add(w["id"])

    return ext_ids


def _diag_dump_model(all_elems, ext_wall_ids):
    """One-shot diagnostic dump to the guides log: every door/window in the
    view (with its host and whether that host was detected as exterior) and
    every exterior wall (kind, orientation, group membership). Pure logging --
    no model changes."""
    try:
        wall_ids_in_view = set(ei["element"].Id.IntegerValue
                               for ei in all_elems)
        _glog(u"--- DIAG walls: {} in view, {} exterior ---".format(
            len(all_elems), len(ext_wall_ids)))
        for ei in all_elems:
            w = ei["element"]
            wid = w.Id.IntegerValue
            if wid not in ext_wall_ids:
                continue
            try:
                kind = str(w.WallType.Kind)
            except Exception:
                kind = u"?"
            try:
                o = w.Orientation
                orient = u"({:.2f},{:.2f})".format(o.X, o.Y)
            except Exception:
                orient = u"?"
            try:
                gid = w.GroupId.IntegerValue
            except Exception:
                gid = -1
            _glog(u"DIAG ext wall id={} kind={} orient={} group={} "
                  u"bbox_x=({},{}) bbox_y=({},{})".format(
                      wid, kind, orient, gid,
                      int(round(ft_to_mm(ei["min_x"]))),
                      int(round(ft_to_mm(ei["max_x"]))),
                      int(round(ft_to_mm(ei["min_y"]))),
                      int(round(ft_to_mm(ei["max_y"])))))
        n_open = 0
        for host_id, elems in _hosted_openings_map().items():
            for elem in elems:
                n_open += 1
                try:
                    cat = elem.Category.Name
                except Exception:
                    cat = u"?"
                try:
                    fam = elem.Symbol.Family.Name
                except Exception:
                    fam = u"?"
                try:
                    gid = elem.GroupId.IntegerValue
                except Exception:
                    gid = -1
                try:
                    loc = elem.Location
                    pt = loc.Point if hasattr(loc, "Point") \
                        else loc.Curve.Evaluate(0.5, True)
                    at = u"({},{})".format(int(round(ft_to_mm(pt.X))),
                                           int(round(ft_to_mm(pt.Y))))
                except Exception:
                    at = u"?"
                _glog(u"DIAG opening id={} cat={} fam='{}' group={} at={} "
                      u"host={} host_in_view={} host_is_ext={}".format(
                          elem.Id.IntegerValue, cat, fam, gid, at, host_id,
                          host_id in wall_ids_in_view,
                          host_id in ext_wall_ids))
        _glog(u"--- DIAG openings total: {} ---".format(n_open))
    except Exception as e:
        _glog(u"DIAG dump EXCEPTION: {}".format(str(e)))


def _dedupe_dimension_pairs(pairs):
    """Sort reference/coordinate pairs and remove coincident references."""
    if not pairs:
        return []
    pairs = sorted(pairs, key=lambda item: (item[1], item[0] is _NO_REF))
    tolerance = mm_to_ft(1)
    result = []
    for ref, coord in pairs:
        if not result or abs(coord - result[-1][1]) > tolerance:
            result.append((ref, coord))
        elif result[-1][0] is _NO_REF and ref is not _NO_REF:
            result[-1] = (ref, coord)
    return result


def _continuous_exterior_pairs(all_elems, ext_wall_ids, axis, include_openings,
                               side=None, perp_mid=None):
    """Build continuous references for one exterior dimension direction.

    When ``side`` ("min" or "max") and ``perp_mid`` are given, the per-wall end
    edges and openings are restricted to the wall on that side of the building,
    so a guide near one facade does NOT reach across and pick up the opposite
    facade's openings.

    ``_find_exterior_face_refs`` returns EVERY exterior face along the axis --
    both facades plus interior jog faces. Only the two building-END extremes are
    legitimate shared endpoints for a side chain; the rest are either the far
    facade (which produced cross-facade segments) or jog faces one wall-thickness
    from a corner (which produced thickness slivers). So when a side is requested
    we keep only those two extremes and let the side-filtered wall end edges
    supply every real break in between.
    """
    envelope = _find_exterior_face_refs(all_elems, axis)
    if side is not None and perp_mid is not None:
        detail_pairs = []
        if envelope:
            detail_pairs = [min(envelope, key=lambda rc: rc[1]),
                            max(envelope, key=lambda rc: rc[1])]
    else:
        detail_pairs = list(envelope)
    opening_pairs = []

    for ei in all_elems:
        wall = ei["element"]
        if ei["element"].Id.IntegerValue not in ext_wall_ids:
            continue
        if not isinstance(wall, Wall):
            continue
        try:
            orient = wall.Orientation
            runs_on_axis = (
                axis == "x" and abs(_ly(orient)) > 0.7
            ) or (
                axis == "y" and abs(_lx(orient)) > 0.7
            )
            if not runs_on_axis:
                continue

            # Restrict to the near-side facade when a side is requested.
            if side is not None and perp_mid is not None:
                if axis == "x":
                    wc = (ei["min_y"] + ei["max_y"]) / 2.0
                else:
                    wc = (ei["min_x"] + ei["max_x"]) / 2.0
                w_side = "min" if wc < perp_mid else "max"
                if w_side != side:
                    continue

            if _is_curtain(wall):
                # Its ends, measured through helper lines (see _NO_REF).
                if axis == "x":
                    detail_pairs.extend([(_NO_REF, ei["min_x"]), (_NO_REF, ei["max_x"])])
                else:
                    detail_pairs.extend([(_NO_REF, ei["min_y"]), (_NO_REF, ei["max_y"])])
                continue
            # End edges preserve every break in the continuous exterior line.
            detail_pairs.extend(_get_wall_end_edge_refs(wall, orient, axis))
            if include_openings:
                opening_pairs.extend(_collect_opening_face_refs(wall, axis))
        except Exception:
            continue

    if include_openings:
        return _dedupe_dimension_pairs(detail_pairs + opening_pairs)
    return _dedupe_dimension_pairs(detail_pairs)


def _facade_segment_pairs(all_elems, ext_wall_ids, axis, side, perp_mid):
    """Tier-2 references: the building facade SEGMENTS, ignoring openings.

    Walls that lie on the same facade line (same perpendicular position) are
    merged into one run even if the model splits them at an opening, so the
    dimension breaks only at real corners / jogs (a change in the facade's
    perpendicular position) and at the building ends. Openings are not used.
    """
    # Envelope perpendicular faces. Only the two EXTREME ones (building ends)
    # are shared endpoints for this side; middle faces belong to a jog on ONE
    # facade and must not be injected into the other facade's chain.
    envelope = _find_exterior_face_refs(all_elems, axis)
    envelope_ends = []
    if envelope:
        envelope_ends = [
            min(envelope, key=lambda rc: rc[1]),
            max(envelope, key=lambda rc: rc[1]),
        ]
    # Construction-noise tolerance only -- any real jog/protrusion (a wall
    # stepping out even by less than a wall thickness) must still break the
    # run, so this stays tight rather than a generous "looks like a corner"
    # margin.
    perp_tol = mm_to_ft(INTERSECT_TOL_MM)
    match_tol = mm_to_ft(300)

    pieces = []
    endrefs = []
    for ei in all_elems:
        wall = ei["element"]
        if ei["element"].Id.IntegerValue not in ext_wall_ids:
            continue
        if not isinstance(wall, Wall):
            continue
        try:
            orient = wall.Orientation
            runs_on_axis = (
                axis == "x" and abs(_ly(orient)) > 0.7
            ) or (
                axis == "y" and abs(_lx(orient)) > 0.7
            )
            if not runs_on_axis:
                continue
            if axis == "x":
                wc = (ei["min_y"] + ei["max_y"]) / 2.0
                c_lo, c_hi = ei["min_x"], ei["max_x"]
            else:
                wc = (ei["min_x"] + ei["max_x"]) / 2.0
                c_lo, c_hi = ei["min_y"], ei["max_y"]
            if perp_mid is not None and side is not None:
                if ("min" if wc < perp_mid else "max") != side:
                    continue
            pieces.append({"c_lo": c_lo, "c_hi": c_hi, "perp": wc})
            if _is_curtain(wall):
                endrefs.append((_NO_REF, c_lo))
                endrefs.append((_NO_REF, c_hi))
                continue
            for ref, coord in _get_wall_end_edge_refs(wall, orient, axis):
                endrefs.append((ref, coord))
        except Exception:
            continue

    if not pieces:
        return _dedupe_dimension_pairs(envelope_ends)

    # Sweep left-to-right; same-perp neighbours extend the run (openings vanish),
    # a perp change starts a new run (a real jog / corner).
    pieces.sort(key=lambda p: p["c_lo"])
    runs = []
    for p in pieces:
        if runs and abs(p["perp"] - runs[-1]["perp"]) < perp_tol:
            runs[-1]["c_hi"] = max(runs[-1]["c_hi"], p["c_hi"])
            runs[-1]["c_lo"] = min(runs[-1]["c_lo"], p["c_lo"])
        else:
            runs.append({"c_lo": p["c_lo"], "c_hi": p["c_hi"],
                         "perp": p["perp"]})

    break_coords = []
    for r in runs:
        break_coords.append(r["c_lo"])
        break_coords.append(r["c_hi"])

    # Map each break coordinate to the nearest real face reference. Only the
    # near-side wall end edges and the two building-end corners are candidates,
    # so a far-facade jog can never appear in this side's chain.
    all_refs = endrefs + envelope_ends
    pairs = []
    for bc in break_coords:
        best = None
        best_d = None
        for ref, coord in all_refs:
            d = abs(coord - bc)
            if best_d is None or d < best_d:
                best_d = d
                best = ref
        if best is not None and best_d <= match_tol:
            pairs.append((best, bc))
    pairs.extend(envelope_ends)  # guarantee the outer building corners
    return _dedupe_dimension_pairs(pairs)


def make_continuous_exterior_chains(all_elems, ext_wall_ids, dims_to_adjust):
    """Create three continuous exterior tiers for X and Y directions."""
    created = 0

    for axis in ("x", "y"):
        tier1 = _continuous_exterior_pairs(all_elems, ext_wall_ids, axis, True)
        tier2 = _continuous_exterior_pairs(all_elems, ext_wall_ids, axis, False)
        if len(tier2) < 2:
            continue

        # Always measure from the outermost selected exterior wall side.
        exterior_elems = [
            ei for ei in all_elems
            if ei["element"].Id.IntegerValue in ext_wall_ids
        ]
        if not exterior_elems:
            continue
        perp_base = min(
            ei["min_y"] if axis == "x" else ei["min_x"]
            for ei in exterior_elems
        )

        c_min = tier2[0][1]
        c_max = tier2[-1][1]

        def create_tier(pairs, offset_mm, label):
            if len(pairs) < 2:
                return 0
            refs = [ref for ref, unused_coord in pairs]
            offset = mm_to_ft(offset_mm)
            perp = perp_base - offset
            if axis == "x":
                p0 = XYZ(c_min, perp, 0)
                p1 = XYZ(c_max, perp, 0)
            else:
                p0 = XYZ(perp, c_min, 0)
                p1 = XYZ(perp, c_max, 0)
            dim = make_dim(refs, p0, p1, label)
            if dim:
                dims_to_adjust.append(dim)
                return 1
            return 0

        created += create_tier(tier1, OFFSET_1_MM, "continuous-tier1-" + axis)
        created += create_tier(tier2, OFFSET_2_MM, "continuous-tier2-" + axis)
        created += create_tier(
            [tier2[0], tier2[-1]], OFFSET_3_MM,
            "continuous-overall-" + axis
        )

    return created


# ---------------------------------------------------------------------------
# Guide-line workflow (two-click exterior dimensioning)
# ---------------------------------------------------------------------------
# Click 1: draw three model lines per axis (opening / facade / overall) at the
#          default offsets, then stop so the user can move them.
# Click 2: read each guide line's position and place the matching dimension tier
#          along it, then delete the guide lines.

def _guide_comment(axis, tier, side, fkey=u""):
    c = u"{}|{}|{}|{}".format(GUIDE_MARK, axis, tier, side)
    return c + u"|" + fkey if fkey else c


def _get_comment(elem):
    """Locale-independent read of the Comments parameter (Hebrew Revit safe)."""
    try:
        p = elem.get_Parameter(BuiltInParameter.ALL_MODEL_INSTANCE_COMMENTS)
        if p:
            return p.AsString()
    except Exception:
        pass
    return None


# --- Guide tagging via Line Styles -----------------------------------------
# Model lines do NOT reliably carry the Comments parameter, so tagging guides
# through Comments silently fails. Their Line Style (a subcategory of "Lines")
# always exists, persists across copy/move, and is locale-independent, so it is
# used as the durable tag. Names encode the guide role; "|" is illegal in Revit
# category names, so "_" is used as the separator.
#   exterior: AUTODIM_GUIDE_<axis>_<tier>_<side>   e.g. AUTODIM_GUIDE_x_1_min
#   interior: AUTODIM_IGUIDE_<axis>                e.g. AUTODIM_IGUIDE_x

def _guide_style_name(axis, tier, side, fkey=u""):
    n = u"{}_{}_{}_{}".format(GUIDE_MARK, axis, tier, side)
    return n + u"_" + fkey if fkey else n


def _iguide_style_name(axis):
    return u"{}_{}".format(IGUIDE_MARK, axis)


def _get_or_create_line_style(name):
    """Return the projection GraphicsStyle for the "Lines" subcategory `name`,
    creating the subcategory if it does not exist. Must run in a transaction."""
    cats = doc.Settings.Categories
    lines_cat = cats.get_Item(BuiltInCategory.OST_Lines)
    subs = lines_cat.SubCategories
    sub = None
    try:
        if subs.Contains(name):
            sub = subs.get_Item(name)
    except Exception:
        sub = None
    if sub is None:
        for sc in subs:
            if sc.Name == name:
                sub = sc
                break
    if sub is None:
        sub = cats.NewSubcategory(lines_cat, name)
    # Force the guide style to be bright red and bold so the guide lines are
    # always clearly visible (a freshly recreated subcategory is otherwise a thin
    # near-invisible default).
    try:
        sub.LineColor = Color(255, 0, 0)
    except Exception:
        pass
    try:
        sub.SetLineWeight(6, GraphicsStyleType.Projection)
    except Exception:
        pass
    return sub.GetGraphicsStyle(GraphicsStyleType.Projection)


def _apply_line_style(mc, name):
    """Tag a model line with the named line style; ignore if unsupported."""
    try:
        mc.LineStyle = _get_or_create_line_style(name)
    except Exception:
        pass


def _purge_guide_line_styles():
    """Delete every AUTODIM_* line style subcategory from Object Styles. Any
    lines still using one revert to the default style. Must run in a
    transaction; call only after the guide lines themselves are deleted."""
    removed = 0
    try:
        lines_cat = doc.Settings.Categories.get_Item(BuiltInCategory.OST_Lines)
        victims = []
        for sc in lines_cat.SubCategories:
            try:
                nm = sc.Name
            except Exception:
                continue
            if nm and (nm.startswith(GUIDE_MARK) or nm.startswith(IGUIDE_MARK)):
                victims.append(sc.Id)
        for sid in victims:
            try:
                doc.Delete(sid)
                removed += 1
            except Exception:
                pass
    except Exception:
        pass
    return removed


def _line_style_name(ce):
    """Name of a curve element's line style, or None."""
    try:
        gs = ce.LineStyle
        if gs is None:
            return None
        try:
            return gs.Name
        except Exception:
            return gs.GraphicsStyleCategory.Name
    except Exception:
        return None


def _collect_model_lines():
    """Guide lines are DETAIL curves in the active view (view-specific, so they
    are always visible in the plan regardless of level elevation, view range,
    crop, or worksets). Collect every curve element in this view."""
    out = []
    try:
        col = FilteredElementCollector(doc, view.Id).OfCategory(
            BuiltInCategory.OST_Lines).WhereElementIsNotElementType()
        for ce in col:
            if isinstance(ce, CurveElement):
                out.append(ce)
    except Exception:
        pass
    return out


def _level_elevation():
    """Active plan's level elevation. Unlike _make_sketch_plane this creates
    nothing, so it is safe to call with no transaction open (the interactive
    guide picking needs the elevation between transactions)."""
    try:
        gl = view.GenLevel
        if gl is not None:
            return gl.Elevation
    except Exception:
        pass
    return 0.0


def _make_sketch_plane():
    """Horizontal sketch plane at the active plan's level elevation."""
    elev = 0.0
    gl_name = "none"
    try:
        gl = view.GenLevel
        if gl is not None:
            elev = gl.Elevation
            try:
                gl_name = gl.Name
            except Exception:
                gl_name = "?"
    except Exception:
        pass
    _glog(u"sketch plane: level='{}' elev_mm={}".format(
        gl_name, int(round(ft_to_mm(elev)))))
    plane = Plane.CreateByNormalAndOrigin(XYZ.BasisZ, XYZ(0, 0, elev))
    return SketchPlane.Create(doc, plane), elev


def _max_wall_thickness(exterior_elems):
    """Largest exterior wall thickness (feet), for the thickness-sliver filter.
    Falls back to a modest default if no width can be read."""
    widths = []
    for ei in exterior_elems:
        try:
            w = ei["element"].Width
            if w and w > 0:
                widths.append(w)
        except Exception:
            continue
    if widths:
        return max(widths)
    return mm_to_ft(300)


def _drop_thickness_refs(pairs, min_ft):
    """Remove chain references that would create a segment at or below one wall
    thickness, so the exterior string never shows a wall-thickness dimension.

    Keeps the outermost reference on each end (the true building extent) and
    drops the inner face of the corner/jog that sits a thickness away."""
    if len(pairs) <= 2:
        return pairs
    ordered = sorted(pairs, key=lambda item: item[1])
    kept = [ordered[0]]
    for p in ordered[1:-1]:
        if abs(p[1] - kept[-1][1]) > min_ft:
            kept.append(p)
    last = ordered[-1]
    if abs(last[1] - kept[-1][1]) > min_ft:
        kept.append(last)
    else:
        # A sliver at the far end: keep the outer face, drop the inner one.
        kept[-1] = last
    return kept


def _wall_envelope(exterior_elems):
    """Bounding box of the exterior walls only, in feet."""
    return {
        "min_x": min(ei["min_x"] for ei in exterior_elems),
        "max_x": max(ei["max_x"] for ei in exterior_elems),
        "min_y": min(ei["min_y"] for ei in exterior_elems),
        "max_y": max(ei["max_y"] for ei in exterior_elems),
    }


def _touches_envelope(bb, env):
    """True when a bounding box overlaps the exterior wall envelope.

    This is the whole filter for "is it attached to the building". A balcony
    slab or a canopy always overlaps the facade it hangs from; a detached site
    slab, a neighbouring block or a linked context model does not -- so neither
    can drag the guides halfway across the sheet. Nothing here is a distance
    threshold, which is why it holds on any plan.
    """
    if bb.Max.X < env["min_x"] or bb.Min.X > env["max_x"]:
        return False
    if bb.Max.Y < env["min_y"] or bb.Min.Y > env["max_y"]:
        return False
    return True


# Cached per run so the four sides do not re-collect the same elements. Reset
# alongside the hosted-openings cache at the start of each command.
_AD_PROTRUSION_CACHE = {}


def _reset_protrusion_cache():
    _AD_PROTRUSION_CACHE.clear()
    try:
        _AD_BLD_EXTENT_CACHE.clear()
    except NameError:
        pass


def _local_extent(elem):
    """(min_lx, max_lx, min_ly, max_ly) of elem's real solid geometry in the
    current frame, or None. A world bounding box of a rotated element is too
    big once turned into the frame, so the edges themselves are measured."""
    opt = Options()
    try:
        geo = elem.get_Geometry(opt)
    except Exception:
        geo = None
    if not geo:
        return None
    xs = []
    ys = []
    stack = [item for item in geo]
    while stack:
        item = stack.pop()
        if isinstance(item, GeometryInstance):
            try:
                inst = item.GetInstanceGeometry()
            except Exception:
                inst = None
            if inst:
                for sub in inst:
                    stack.append(sub)
            continue
        if not isinstance(item, Solid) or item.Edges.Size == 0:
            continue
        for edge in item.Edges:
            try:
                pts = edge.Tessellate()
            except Exception:
                continue
            for q in pts:
                xs.append(_lx(q))
                ys.append(_ly(q))
    if not xs:
        return None
    return min(xs), max(xs), min(ys), max(ys)


def _protruding_envelope(exterior_elems):
    """The exterior wall envelope widened to cover whatever hangs off it.

    Returns the same four keys as ``_wall_envelope``. With
    ``AVOID_PROTRUDING_ELEMENTS`` off, or when nothing overhangs, the values are
    the wall envelope unchanged -- so guides land exactly where they always did.
    """
    fkey = _AD_FRAME["key"]
    if fkey in _AD_PROTRUSION_CACHE:
        return _AD_PROTRUSION_CACHE[fkey]

    env = _wall_envelope(exterior_elems)
    out = dict(env)
    if not AVOID_PROTRUDING_ELEMENTS:
        _AD_PROTRUSION_CACHE[fkey] = out
        return out

    hits = 0
    for cat in PROTRUDING_CATEGORIES:
        try:
            elems = FilteredElementCollector(doc, view.Id) \
                .OfCategory(cat).WhereElementIsNotElementType().ToElements()
        except Exception:
            continue
        for e in elems:
            if _AD_FRAME["id"]:
                try:
                    bb = e.get_BoundingBox(view) or e.get_BoundingBox(None)
                except Exception:
                    bb = None
                if bb is None:
                    continue
                ext = (bb.Min.X, bb.Max.X, bb.Min.Y, bb.Max.Y)
            else:
                ext = _local_extent(e)
                if ext is None:
                    continue
            # Same test as _touches_envelope, in frame coordinates.
            if ext[1] < env["min_x"] or ext[0] > env["max_x"] \
                    or ext[3] < env["min_y"] or ext[2] > env["max_y"]:
                continue
            if (ext[0] < out["min_x"] or ext[1] > out["max_x"]
                    or ext[2] < out["min_y"] or ext[3] > out["max_y"]):
                hits += 1
            out["min_x"] = min(out["min_x"], ext[0])
            out["max_x"] = max(out["max_x"], ext[1])
            out["min_y"] = min(out["min_y"], ext[2])
            out["max_y"] = max(out["max_y"], ext[3])

    _glog(u"protrusions frame '{}': {} overhanging elems; walls "
          u"x[{},{}] y[{},{}] -> guides x[{},{}] y[{},{}] (mm)".format(
              fkey, hits,
              int(round(ft_to_mm(env["min_x"]))),
              int(round(ft_to_mm(env["max_x"]))),
              int(round(ft_to_mm(env["min_y"]))),
              int(round(ft_to_mm(env["max_y"]))),
              int(round(ft_to_mm(out["min_x"]))),
              int(round(ft_to_mm(out["max_x"]))),
              int(round(ft_to_mm(out["min_y"]))),
              int(round(ft_to_mm(out["max_y"])))))
    _AD_PROTRUSION_CACHE[fkey] = out
    return out


def _exterior_tier_geometry(all_elems, ext_wall_ids, axis, bld=None):
    """Shared geometry for both guide creation and dimensioning along one axis.

    Returns a dict (c_min, c_max, perp_base, tier1/tier2/overall ref pairs) or
    None when there is nothing to dimension on this axis.
    """
    tier2 = _continuous_exterior_pairs(all_elems, ext_wall_ids, axis, False)
    if len(tier2) < 2:
        return None
    exterior_elems = [
        ei for ei in all_elems
        if ei["element"].Id.IntegerValue in ext_wall_ids
    ]
    if not exterior_elems:
        return None
    # Two perpendicular extremes so tiers can be placed on BOTH sides:
    #   axis "x": perp_min = bottom (min Y), perp_max = top (max Y)
    #   axis "y": perp_min = left  (min X), perp_max = right (max X)
    perp_min = min(
        ei["min_y"] if axis == "x" else ei["min_x"]
        for ei in exterior_elems
    )
    perp_max = max(
        ei["max_y"] if axis == "x" else ei["max_x"]
        for ei in exterior_elems
    )
    perp_mid = (perp_min + perp_max) / 2.0

    # Where the guide LINES go. perp_min/perp_max stay wall-based above, because
    # they decide which facade a wall belongs to (perp_mid) and must not move
    # when a balcony appears. Only the line position is pushed outward.
    prot = _protruding_envelope(exterior_elems)
    guide_min = prot["min_y"] if axis == "x" else prot["min_x"]
    guide_max = prot["max_y"] if axis == "x" else prot["max_x"]

    # Wall-thickness tolerance, derived from the actual exterior walls (no
    # hardcoded distance). Any exterior chain segment at or below this length is
    # a wall-thickness sliver and is dropped, so we never dimension a thickness.
    # Factor > 1 covers mitered/joined corners, where the end-cap face sits a
    # bit further than one nominal thickness from the outer envelope face.
    thick_tol = _max_wall_thickness(exterior_elems) * 1.6

    # Side-aware tiers: a guide on the "min" facade references only min-side
    # walls/openings, and likewise for "max" — so dimensions never reach across
    # the building to the opposite facade. Envelope endpoints are shared.
    def _pairs(open_, side):
        return _continuous_exterior_pairs(
            all_elems, ext_wall_ids, axis, open_, side=side, perp_mid=perp_mid)

    return {
        "axis": axis,
        "c_min": min(tier2[0][1], bld[0]) if bld else tier2[0][1],
        "c_max": max(tier2[-1][1], bld[1]) if bld else tier2[-1][1],
        "bld": bld,
        "perp_mid": perp_mid,
        "perp_min": perp_min,
        "perp_max": perp_max,
        "guide_min": guide_min,
        "guide_max": guide_max,
        "thick_tol": thick_tol,
        "tier1_min": _pairs(True, "min"),
        "tier1_max": _pairs(True, "max"),
        "tier2_min": _facade_segment_pairs(
            all_elems, ext_wall_ids, axis, "min", perp_mid),
        "tier2_max": _facade_segment_pairs(
            all_elems, ext_wall_ids, axis, "max", perp_mid),
        "overall": [tier2[0], tier2[-1]],
    }


def _angle90(v):
    """Plan angle of v folded into [0, 90deg): walls square to each other share it."""
    return math.atan2(v.Y, v.X) % (math.pi / 2.0)


def _angle_gap90(a, b):
    d = abs(a - b) % (math.pi / 2.0)
    return min(d, math.pi / 2.0 - d)


def _exterior_frames(all_elems, ext_wall_ids):
    """Wall angles of the facades, one per family of square-to-each-other
    exterior walls (radians, frame 0 first when present). Each angle comes
    from the longest wall of its family; one within FRAME_TOL_DEG of square is
    snapped to exactly 0 so a square plan keeps its plain X/Y frame."""
    tol = math.radians(FRAME_TOL_DEG)
    walls = []
    for ei in all_elems:
        wall = ei["element"]
        if not isinstance(wall, Wall) or wall.Id.IntegerValue not in ext_wall_ids:
            continue
        ln = _wall_line(wall)
        if ln is None:
            continue
        walls.append((ln.Length, _angle90(ln.Direction)))
    walls.sort(key=lambda w: -w[0])
    reps = []
    for unused_len, ang in walls:
        if any(_angle_gap90(ang, r) <= tol for r in reps):
            continue
        reps.append(ang)
    reps = [0.0 if _angle_gap90(r, 0.0) <= tol else r for r in reps]
    reps.sort(key=lambda r: (r != 0.0, r))
    return reps or [0.0]


def _wall_extent(wall):
    """(min_lx, max_lx, min_ly, max_ly) of a wall in the active frame. Falls
    back to the location line widened by the wall width when the wall has no
    solid of its own (a curtain wall is only panels + mullions)."""
    ext = _local_extent(wall)
    if ext is not None:
        return ext
    ln = _wall_line(wall)
    if ln is None:
        return None
    try:
        half = max(wall.Width, 0.0) / 2.0
    except Exception:
        half = 0.0
    n = _unit2(wall.Orientation) or XYZ(0, 0, 0)
    pts = []
    for k in (0, 1):
        q = ln.GetEndPoint(k)
        for sgn in (-1.0, 1.0):
            pts.append(XYZ(q.X + n.X * half * sgn, q.Y + n.Y * half * sgn, 0))
    xs = [_lx(q) for q in pts]
    ys = [_ly(q) for q in pts]
    return min(xs), max(xs), min(ys), max(ys)


# (frame key, axis) -> (lo, hi) of the whole building; reset each command.
_AD_BLD_EXTENT_CACHE = {}


def _building_extent(all_elems, ext_wall_ids, axis):
    """(lo, hi) of ALL exterior walls, at every angle, along ``axis`` of the
    active frame: where the building really starts and ends when measured
    parallel to this frame's facades. The overall row always spans this, so it
    reaches a corner even when that corner belongs to a wall at another angle."""
    key = (_AD_FRAME["key"], axis)
    if key in _AD_BLD_EXTENT_CACHE:
        return _AD_BLD_EXTENT_CACHE[key]
    lo = hi = None
    for ei in all_elems:
        wall = ei["element"]
        if not isinstance(wall, Wall) or wall.Id.IntegerValue not in ext_wall_ids:
            continue
        ext = _wall_extent(wall)
        if ext is None:
            continue
        a, b = (ext[0], ext[1]) if axis == "x" else (ext[2], ext[3])
        lo = a if lo is None else min(lo, a)
        hi = b if hi is None else max(hi, b)
    out = (lo, hi) if lo is not None else None
    _AD_BLD_EXTENT_CACHE[key] = out
    return out


def _frame_elems(all_elems, angle):
    """Wall infos belonging to the frame at ``angle``, with min/max_x/y in the
    frame's own coordinates. Must be called with that frame active.

    Frame 0 hands back the original infos (world bbox, exactly as before) but
    without walls at another angle, which could never share its chains. Curved
    walls stay in frame 0, as they always were."""
    tol = math.radians(FRAME_TOL_DEG)
    out = []
    for ei in all_elems:
        wall = ei["element"]
        ln = _wall_line(wall) if isinstance(wall, Wall) else None
        if ln is None:
            if angle == 0.0:
                out.append(ei)
            continue
        if _angle_gap90(_angle90(ln.Direction), angle) > tol:
            continue
        if angle == 0.0:
            out.append(ei)
            continue
        ext = _wall_extent(wall)
        if ext is None:
            continue
        info = dict(ei)
        info["min_x"], info["max_x"], info["min_y"], info["max_y"] = ext
        info["cx"] = (ext[0] + ext[1]) / 2.0
        info["cy"] = (ext[2] + ext[3]) / 2.0
        info["w_ft"] = ext[1] - ext[0]
        info["d_ft"] = ext[3] - ext[2]
        out.append(info)
    return out


def _side_extent(elems_f, ext_wall_ids, axis, side, perp_mid):
    """(lo, hi, total_length) along ``axis`` of the active frame's exterior
    walls that run along it on that side of the building, or None when the
    side has no facade at this angle (it then gets no rows in this frame)."""
    lo = hi = None
    total = 0.0
    for ei in elems_f:
        wall = ei["element"]
        if not isinstance(wall, Wall) or wall.Id.IntegerValue not in ext_wall_ids:
            continue
        try:
            orient = wall.Orientation
        except Exception:
            continue
        if axis == "x":
            if abs(_ly(orient)) <= 0.7:
                continue
            wc = (ei["min_y"] + ei["max_y"]) / 2.0
            a, b = ei["min_x"], ei["max_x"]
        else:
            if abs(_lx(orient)) <= 0.7:
                continue
            wc = (ei["min_x"] + ei["max_x"]) / 2.0
            a, b = ei["min_y"], ei["max_y"]
        if ("min" if wc < perp_mid else "max") != side:
            continue
        lo = a if lo is None else min(lo, a)
        hi = b if hi is None else max(hi, b)
        total += b - a
    if lo is None:
        return None
    return lo, hi, total


def _side_target(all_elems, ext_wall_ids, elems_f, axis, side, perp_mid):
    """(lo, hi) along ``axis`` that every row on this side must span: from
    corner to corner of the facade.

    Starts from the side's own facade walls, then reaches out to the corners
    made by the NEXT facades: every exterior wall (at any angle) that runs
    across this side contributes the end nearest to this side, at its outer
    face -- e.g. the top of the east wall is the NE corner of the north rows.
    Only ends lying in this side's half of the building count, so a wider wing
    at the far side cannot stretch the rows. On a square building this is the
    same span as before."""
    se = _side_extent(elems_f, ext_wall_ids, axis, side, perp_mid)
    if se is None:
        return None
    lo, hi = se[0], se[1]
    axis_vec = _to_world(1.0, 0.0, 0.0) if axis == "x" else _to_world(0.0, 1.0, 0.0)

    def _along(q):
        return _lx(q) if axis == "x" else _ly(q)

    def _perp(q):
        return _ly(q) if axis == "x" else _lx(q)

    for ei in all_elems:
        wall = ei["element"]
        if not isinstance(wall, Wall) or wall.Id.IntegerValue not in ext_wall_ids:
            continue
        ln = _wall_line(wall)
        if ln is None:
            continue
        w = _unit2(ln.Direction)
        if w is None or abs(_dot2(w, axis_vec)) >= 0.7:
            continue   # runs along this side, not across it
        ends = [ln.GetEndPoint(0), ln.GetEndPoint(1)]
        e = max(ends, key=_perp) if side == "max" else min(ends, key=_perp)
        if (_perp(e) > perp_mid) != (side == "max"):
            continue
        try:
            half = max(wall.Width, 0.0) / 2.0
        except Exception:
            half = 0.0
        n = _unit2(wall.Orientation) or XYZ(0, 0, 0)
        for sgn in (-1.0, 1.0):
            c = _along(XYZ(e.X + n.X * half * sgn, e.Y + n.Y * half * sgn, 0))
            lo = min(lo, c)
            hi = max(hi, c)
    return lo, hi


# Tier number -> default offset from the outer exterior face (mm).
GUIDE_TIER_OFFSETS = ((1, OFFSET_1_MM), (2, OFFSET_2_MM), (3, OFFSET_3_MM))


def _create_guide_line(sp, axis, tier, side, c_min, c_max, perp, elev):
    """Guide line in the ACTIVE frame (c along the axis, perp across it)."""
    if axis == "x":
        p0 = _to_world(c_min, perp, elev)
        p1 = _to_world(c_max, perp, elev)
    else:
        p0 = _to_world(perp, c_min, elev)
        p1 = _to_world(perp, c_max, elev)
    fkey = _AD_FRAME["key"]
    ln = Line.CreateBound(p0, p1)
    # Detail curve (view-specific) instead of model line, so guides always show
    # in this plan regardless of level elevation / view range / crop / worksets.
    mc = doc.Create.NewDetailCurve(view, ln)
    # Durable tag = line style. Comments is also set as a best-effort fallback.
    _apply_line_style(mc, _guide_style_name(axis, tier, side, fkey))
    p = mc.get_Parameter(BuiltInParameter.ALL_MODEL_INSTANCE_COMMENTS)
    if p is not None and not p.IsReadOnly:
        p.Set(_guide_comment(axis, tier, side, fkey))
    applied = _line_style_name(mc)
    _glog(u"guide {}-t{}-{}{}: ({},{})->({},{}) z_mm={} style='{}'".format(
        axis, tier, side, u"-" + fkey if fkey else u"",
        int(round(ft_to_mm(p0.X))), int(round(ft_to_mm(p0.Y))),
        int(round(ft_to_mm(p1.X))), int(round(ft_to_mm(p1.Y))),
        int(round(ft_to_mm(elev))), applied))
    return mc


def create_exterior_guides(all_elems, ext_wall_ids):
    """Click 1: three guide lines on every facade side, per facade angle.

    Each wall angle in the facades is its own frame, so a rotated wing gets its
    rows parallel to its own walls. Every side of the building is dimensioned
    by ONE frame only: of the frames that have facade walls facing that way,
    the one with the most wall length there. A few short walls at another
    angle can therefore never put a second, skewed set of rows on a side."""
    sp, elev = _make_sketch_plane()
    created = 0
    frames = _exterior_frames(all_elems, ext_wall_ids)
    _glog(u"facade frames (deg): {}".format(
        [round(math.degrees(f), 3) for f in frames]))
    cands = []   # [angle, axis, side, geo, outward world normal, wall length]
    try:
        for angle in frames:
            _set_frame(angle)
            elems_f = _frame_elems(all_elems, angle)
            for axis in ("x", "y"):
                bld = _building_extent(all_elems, ext_wall_ids, axis)
                geo = _exterior_tier_geometry(elems_f, ext_wall_ids, axis, bld)
                if not geo:
                    continue
                for side in ("min", "max"):
                    se = _side_extent(elems_f, ext_wall_ids, axis, side,
                                      geo["perp_mid"])
                    if se is None:
                        _glog(u"frame '{}' axis {} side {}: no facade, no rows".format(
                            _AD_FRAME["key"], axis, side))
                        continue
                    sgn = -1.0 if side == "min" else 1.0
                    normal = _to_world(0.0, sgn, 0.0) if axis == "x" \
                        else _to_world(sgn, 0.0, 0.0)
                    cands.append([angle, axis, side, geo, normal, se[2]])
        for c in cands:
            rivals = [o for o in cands if o is not c and o[0] != c[0]
                      and _dot2(o[4], c[4]) > 0.7]
            if any(o[5] > c[5] for o in rivals):
                _glog(u"frame '{}' axis {} side {}: {} mm of wall loses this side "
                      u"to another angle, no rows".format(
                          _frame_key(c[0]), c[1], c[2], int(round(ft_to_mm(c[5])))))
                continue
            angle, axis, side, geo = c[0], c[1], c[2], c[3]
            _set_frame(angle)
            span = _side_target(all_elems, ext_wall_ids,
                                _frame_elems(all_elems, angle), axis, side,
                                geo["perp_mid"])
            c_lo, c_hi = span if span else (geo["c_min"], geo["c_max"])
            for tier, off_mm in GUIDE_TIER_OFFSETS:
                if side == "min":
                    perp = geo["guide_min"] - mm_to_ft(off_mm)
                else:
                    perp = geo["guide_max"] + mm_to_ft(off_mm)
                _create_guide_line(sp, axis, tier, side, c_lo, c_hi, perp, elev)
                created += 1
    finally:
        _set_frame(0.0)
    return created


def _find_guide_lines():
    """Return existing guide lines as dicts (elem, axis, tier, side, frame,
    mid, perp).

    ``perp`` (frame 0 only) and ``mid`` are read from the line's current
    midpoint, so they reflect any move the user made before dimensioning.
    ``frame`` is the facade-angle key ("" for the plain X/Y frame).
    """
    guides = []
    for ce in _collect_model_lines():
        axis = tier = side = None
        fkey = u""
        # Primary tag: line style name  AUTODIM_GUIDE_<axis>_<tier>_<side>[_<frame>]
        sn = _line_style_name(ce)
        if sn and sn.startswith(GUIDE_MARK + u"_"):
            rest = sn[len(GUIDE_MARK) + 1:].split(u"_")
            if len(rest) in (3, 4):
                axis = rest[0]
                try:
                    tier = int(rest[1])
                except Exception:
                    tier = None
                side = rest[2]
                if len(rest) == 4:
                    fkey = rest[3]
        # Fallback tag: Comments  AUTODIM_GUIDE|<axis>|<tier>|<side>[|<frame>]
        if axis is None:
            c = _get_comment(ce)
            if c and c.startswith(GUIDE_MARK + u"|"):
                parts = c.split(u"|")
                if len(parts) in (4, 5):
                    axis = parts[1]
                    try:
                        tier = int(parts[2])
                    except Exception:
                        tier = None
                    side = parts[3]
                    if len(parts) == 5:
                        fkey = parts[4]
        if axis is None or tier is None:
            continue
        try:
            crv = ce.GeometryCurve
            mid = crv.Evaluate(0.5, True)
            perp = mid.Y if axis == "x" else mid.X
        except Exception:
            continue
        guides.append({"elem": ce, "axis": axis, "tier": tier,
                       "side": side, "perp": perp, "mid": mid,
                       "frame": fkey})
    return guides


def dimension_along_guides(all_elems, ext_wall_ids, guides, dims_to_adjust):
    """Click 2: place a dimension at each guide line's position (all sides),
    each in the facade frame its guide was made for."""
    created = 0
    geo_cache = {}
    _seg_log_reset()
    frames = dict((_frame_key(f), f)
                  for f in _exterior_frames(all_elems, ext_wall_ids))
    elems_cache = {}
    try:
        for g in guides:
            axis = g["axis"]
            fkey = g.get("frame", u"")
            if fkey not in frames:
                _seg_log(u"axis={} tier={} frame={} SKIPPED: no facade at that "
                         u"angle any more".format(axis, g["tier"], fkey))
                continue
            angle = frames[fkey]
            _set_frame(angle)
            if fkey not in elems_cache:
                elems_cache[fkey] = _frame_elems(all_elems, angle)
            elems_f = elems_cache[fkey]
            if (fkey, axis) not in geo_cache:
                geo_cache[(fkey, axis)] = _exterior_tier_geometry(
                    elems_f, ext_wall_ids, axis,
                    _building_extent(all_elems, ext_wall_ids, axis))
            geo = geo_cache[(fkey, axis)]
            if not geo:
                continue
            perp = _ly(g["mid"]) if axis == "x" else _lx(g["mid"])
            tier = g["tier"]
            side = g.get("side")
            if side not in ("min", "max"):
                perp_mid = (geo["perp_min"] + geo["perp_max"]) / 2.0
                side = "min" if perp < perp_mid else "max"
            if tier == 1:
                pairs = geo["tier1_max"] if side == "max" else geo["tier1_min"]
            elif tier == 2:
                pairs = geo["tier2_max"] if side == "max" else geo["tier2_min"]
            else:
                pairs = geo["overall"]
            # Every row on a side spans corner to corner (see _side_target).
            # Where no wall edge sits at a corner (a curtain wall, or a corner
            # made by a wall at another angle) a helper line is measured.
            target = _side_target(all_elems, ext_wall_ids, elems_f, axis, side,
                                  geo["perp_mid"])
            pairs = list(pairs)
            if tier == 3 and target:
                # Overall = this side's corner-to-corner length; references
                # beyond its corners belong to another part of the building.
                ztol = mm_to_ft(ZERO_TOL_MM)
                pairs = [it for it in pairs
                         if target[0] - ztol <= it[1] <= target[1] + ztol]
            n_help = 0
            if target:
                # A side with no referenceable edge at all (curtain wall only)
                # still gets its length, between two helper lines.
                ztol = mm_to_ft(ZERO_TOL_MM)
                lo_c = min(c for unused_r, c in pairs) if pairs else target[1]
                hi_c = max(c for unused_r, c in pairs) if pairs else target[0]
                across = _to_world(0.0, 1.0, 0.0) if axis == "x" \
                    else _to_world(1.0, 0.0, 0.0)
                for c_end, short in ((target[0], target[0] < lo_c - ztol),
                                     (target[1], target[1] > hi_c + ztol)):
                    if not short:
                        continue
                    pairs.append((_NO_REF, c_end))
                    n_help += 1
                if n_help:
                    pairs.sort(key=lambda it: it[1])
            # Exterior rule: never dimension a wall thickness -- drop slivers.
            raw_mm = [int(round(ft_to_mm(c))) for unused_r, c in
                      sorted(pairs, key=lambda it: it[1])]
            ttol = geo.get("thick_tol", mm_to_ft(330))
            pairs = _drop_thickness_refs(pairs, ttol)
            kept_mm = [int(round(ft_to_mm(c))) for unused_r, c in pairs]
            segs_mm = [kept_mm[i + 1] - kept_mm[i] for i in range(len(kept_mm) - 1)]
            _seg_log(u"axis={} tier={} side={} frame='{}' thick_tol_mm={} "
                     u"end_helpers={} n_raw={} n_kept={}"
                     u"\n  raw={}\n  kept={}\n  segs={}".format(
                         axis, tier, side, fkey, int(round(ft_to_mm(ttol))),
                         n_help, len(raw_mm), len(kept_mm), raw_mm, kept_mm,
                         segs_mm))
            if len(pairs) < 2:
                continue
            # Positions without a trustworthy reference (curtain walls, row
            # ends at a corner of another angle) get an invisible helper line.
            across = _to_world(0.0, 1.0, 0.0) if axis == "x" \
                else _to_world(1.0, 0.0, 0.0)
            style = None
            refs = []
            for ref, c in pairs:
                if ref is _NO_REF:
                    if style is None:
                        style = _invisible_line_style()
                    pt = _to_world(c, perp, 0) if axis == "x" \
                        else _to_world(perp, c, 0)
                    mc = _create_helper_line(pt, across, g["mid"].Z, style)
                    if mc is None:
                        continue
                    ref = mc.GeometryCurve.Reference
                refs.append(ref)
            if len(refs) < 2:
                continue
            if axis == "x":
                a = _to_world(geo["c_min"], perp, 0)
                b = _to_world(geo["c_max"], perp, 0)
            else:
                a = _to_world(perp, geo["c_min"], 0)
                b = _to_world(perp, geo["c_max"], 0)
            # Revit places dimension text on the +90deg side of the line
            # direction. For the lower (bottom, axis-x min) string, drawing
            # left->right puts the text on the building side; reverse it so the
            # text sits away from the facade wall, matching the upper string.
            if axis == "x" and side == "min":
                p0, p1 = b, a
            else:
                p0, p1 = a, b
            dim = make_dim(refs, p0, p1, "guide-t{}-{}-{}{}".format(
                tier, axis, g.get("side", ""), u"-" + fkey if fkey else u""))
            _seg_log(u"  -> {}".format(u"created" if dim else u"REVIT REFUSED"))
            if dim:
                dims_to_adjust.append(dim)
                created += 1
    finally:
        _set_frame(0.0)
    return created


def _delete_guides(guides):
    for g in guides:
        try:
            doc.Delete(g["elem"].Id)
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Interior guide lines (one horizontal + one vertical, user copies/moves them)
# ---------------------------------------------------------------------------

def _iguide_comment(axis):
    return u"{}|{}".format(IGUIDE_MARK, axis)


def _aligned_guide_dir(axis, pt, wall_infos):
    """Direction for a guide clicked at pt.

    A VERTICAL guide takes its angle from the vertical walls of the room you
    clicked in: looking left and right from the click, the first wall running
    vertical-ish on each side. A HORIZONTAL guide likewise from the
    horizontal walls above and below. When the two sides disagree the nearer
    wall wins; with none found the guide stays exactly vertical/horizontal.
    Walls elsewhere (fences, planters, a slanted site wall) cannot tilt it."""
    nominal = XYZ(0, 1, 0) if axis == "y" else XYZ(1, 0, 0)
    across = XYZ(1, 0, 0) if axis == "y" else XYZ(0, 1, 0)
    before = None   # (distance, wall dir) nearest wall on the - side
    after = None    # ... and on the + side
    for ei in wall_infos:
        wall = ei["element"]
        if not isinstance(wall, Wall):
            continue
        ln = _wall_line(wall)
        if ln is None:
            continue
        a = ln.GetEndPoint(0)
        b = ln.GetEndPoint(1)
        w = _unit2(b - a)
        if w is None or abs(_dot2(w, nominal)) < 0.7:
            continue
        denom = _cross2(across, w)
        if abs(denom) < 1e-9:
            continue
        length = math.sqrt((b.X - a.X) ** 2 + (b.Y - a.Y) ** 2)
        ap = a - pt
        t = _cross2(ap, w) / denom
        s_on = _cross2(ap, across) / denom
        if s_on < 0 or s_on > length:
            continue
        w = w if _dot2(w, nominal) > 0 else w.Negate()
        if t < 0 and (before is None or -t < before[0]):
            before = (-t, w)
        elif t >= 0 and (after is None or t < after[0]):
            after = (t, w)
    found = [x for x in (before, after) if x is not None]
    if not found:
        return nominal
    found.sort(key=lambda x: x[0])
    return found[0][1]


def _clip_to_box(pt, d, min_x, max_x, min_y, max_y):
    """(t_lo, t_hi) where the line pt + t*d is inside the box, or None."""
    t_lo = -1e30
    t_hi = 1e30
    for p, dv, lo, hi in ((pt.X, d.X, min_x, max_x), (pt.Y, d.Y, min_y, max_y)):
        if abs(dv) < 1e-12:
            if p < lo or p > hi:
                return None
            continue
        t1 = (lo - p) / dv
        t2 = (hi - p) / dv
        t_lo = max(t_lo, min(t1, t2))
        t_hi = min(t_hi, max(t1, t2))
    if t_hi - t_lo < 1e-6:
        return None
    return t_lo, t_hi


def _create_interior_guide(axis, perp, lo, hi, elev):
    """Axis-aligned interior guide (see _create_interior_guide_pts)."""
    if axis == "y":
        return _create_interior_guide_pts(axis, XYZ(perp, lo, elev), XYZ(perp, hi, elev))
    return _create_interior_guide_pts(axis, XYZ(lo, perp, elev), XYZ(hi, perp, elev))


def _create_interior_guide_pts(axis, p0, p1):
    """Create one interior guide line in its own transaction, so it appears on
    the canvas the moment the user clicks rather than at the end of the run."""
    perp = p0.X if axis == "y" else p0.Y
    t = Transaction(doc, u"AutoDimension interior guide")
    t.Start()
    try:
        mc = doc.Create.NewDetailCurve(view, Line.CreateBound(p0, p1))
        _apply_line_style(mc, _iguide_style_name(axis))
        p = mc.get_Parameter(BuiltInParameter.ALL_MODEL_INSTANCE_COMMENTS)
        if p is not None and not p.IsReadOnly:
            p.Set(_iguide_comment(axis))
        t.Commit()
        return True
    except Exception as e:
        t.RollBack()
        _glog(u"interior guide create FAILED axis={} perp_mm={}: {}".format(
            axis, int(round(ft_to_mm(perp))), str(e)))
        return False


def _shift_held():
    """True when Shift was down for the click PickPoint just returned."""
    return (Control.ModifierKeys & Keys.Shift) == Keys.Shift


def pick_and_create_interior_guides(all_elems):
    """Click the interior guides into place, drawing each one immediately.

    Click drops a VERTICAL guide, Shift+click a HORIZONTAL one, in any order,
    each drawn at once. Esc -- or right-click then Cancel on Revit's context
    menu -- finishes. If the Shift state cannot be read, placement falls back to
    a vertical phase then a horizontal one, with Esc ending each.

    Must run in a command context with NO transaction open: PickPoint cannot be
    called inside a transaction, nor from the modeless window at all. Each guide
    therefore gets its own short transaction between picks.

    Returns the number of guides created.
    """
    if not all_elems:
        return 0
    min_x = min(ei["min_x"] for ei in all_elems)
    max_x = max(ei["max_x"] for ei in all_elems)
    min_y = min(ei["min_y"] for ei in all_elems)
    max_y = max(ei["max_y"] for ei in all_elems)
    elev = _level_elevation()

    # Hand focus back to the drawing area before picking. Straight after the
    # ribbon command and the exterior-guide commit, Revit tends to eat the first
    # click or two just to activate the view, and those clicks never reach
    # PickPoint at all (confirmed from the log: every point that DID arrive
    # produced a line).
    try:
        uidoc.RefreshActiveView()
    except Exception:
        pass

    created = 0
    # axis "y" = vertical line (spans Y, positioned by X); "x" = horizontal.
    # None = the Shift key decides per click.
    if _SHIFT_API:
        phases = (
            (None, u"Interior guides: click = VERTICAL, Shift+click = "
                   u"HORIZONTAL, Esc when done"),
        )
    else:
        phases = (
            ("y", u"VERTICAL interior guides: click to place, Esc when done"),
            ("x", u"HORIZONTAL interior guides: click to place, Esc when done"),
        )
    for phase_axis, prompt in phases:
        n_axis = 0
        n_points = 0
        while True:
            try:
                pt = uidoc.Selection.PickPoint(prompt)
            except Exception:
                # Esc / right-click-Cancel raises OperationCanceledException.
                # Any other failure (no work plane, view cannot pick) also just
                # ends this phase instead of killing the whole run.
                break
            if pt is None:
                break
            axis = phase_axis
            if axis is None:
                # Read straight after the pick, before anything else runs.
                axis = "x" if _shift_held() else "y"
            n_points += 1
            # Square to the nearest wall, spanning the building.
            d = _aligned_guide_dir(axis, pt, all_elems)
            span = _clip_to_box(pt, d, min_x, max_x, min_y, max_y)
            if span is None:
                half = math.sqrt((max_x - min_x) ** 2 + (max_y - min_y) ** 2) / 2.0
                span = (-half, half)
            p0 = XYZ(pt.X + d.X * span[0], pt.Y + d.Y * span[0], elev)
            p1 = XYZ(pt.X + d.X * span[1], pt.Y + d.Y * span[1], elev)
            _glog(u"interior guide axis {} at ({},{}) dir=({:.4f},{:.4f})".format(
                axis, int(round(ft_to_mm(pt.X))), int(round(ft_to_mm(pt.Y))),
                d.X, d.Y))
            ok = _create_interior_guide_pts(axis, p0, p1)
            if ok:
                created += 1
                n_axis += 1
        # points vs placed: if they match but you clicked more times than that,
        # the extra clicks were swallowed by Revit before reaching PickPoint.
        _glog(u"interior guides axis {}: {} points picked, {} placed".format(
            phase_axis or u"x/y", n_points, n_axis))

    # Every line here is an explicit request, so there is no seed to skip later.
    _AD_INT_SEEDS["x"] = []
    _AD_INT_SEEDS["y"] = []
    return created


def create_interior_guides(all_elems):
    """Seed one horizontal + one vertical interior guide line through the
    building center, for the user to copy/move. Used when interactive placement
    is turned off (INTERACTIVE_INTERIOR_GUIDES = False).

    axis "x": horizontal line -> measures the N/S walls it crosses.
    axis "y": vertical line   -> measures the E/W walls it crosses.
    """
    if not all_elems:
        return 0
    sp, elev = _make_sketch_plane()
    min_x = min(ei["min_x"] for ei in all_elems)
    max_x = max(ei["max_x"] for ei in all_elems)
    min_y = min(ei["min_y"] for ei in all_elems)
    max_y = max(ei["max_y"] for ei in all_elems)
    cx = (min_x + max_x) / 2.0
    cy = (min_y + max_y) / 2.0
    # Remember the seed positions so untouched seeds are skipped when
    # dimensioning (perp is Y for a horizontal "x" guide, X for a "y" one).
    _AD_INT_SEEDS["x"] = [cy]
    _AD_INT_SEEDS["y"] = [cx]
    lines = [
        ("x", XYZ(min_x, cy, elev), XYZ(max_x, cy, elev)),
        ("y", XYZ(cx, min_y, elev), XYZ(cx, max_y, elev)),
    ]

    created = 0
    for axis, p0, p1 in lines:
        try:
            ln = Line.CreateBound(p0, p1)
            mc = doc.Create.NewDetailCurve(view, ln)
            _apply_line_style(mc, _iguide_style_name(axis))
            p = mc.get_Parameter(BuiltInParameter.ALL_MODEL_INSTANCE_COMMENTS)
            if p is not None and not p.IsReadOnly:
                p.Set(_iguide_comment(axis))
            created += 1
        except Exception:
            continue
    return created


def _find_interior_guides():
    """Return existing interior guide lines as dicts (elem, axis, perp).

    Any copies the user made are picked up too, since they inherit the marker.
    """
    guides = []
    for ce in _collect_model_lines():
        axis = None
        # Primary tag: line style name  AUTODIM_IGUIDE_<axis>
        sn = _line_style_name(ce)
        if sn and sn.startswith(IGUIDE_MARK + u"_"):
            axis = sn[len(IGUIDE_MARK) + 1:]
        # Fallback tag: Comments  AUTODIM_IGUIDE|<axis>
        if axis is None:
            c = _get_comment(ce)
            if c and c.startswith(IGUIDE_MARK + u"|"):
                parts = c.split(u"|")
                if len(parts) == 2:
                    axis = parts[1]
        if axis not in ("x", "y"):
            continue
        try:
            crv = ce.GeometryCurve
            mid = crv.Evaluate(0.5, True)
            perp = mid.Y if axis == "x" else mid.X
            p0 = crv.GetEndPoint(0)
            p1 = crv.GetEndPoint(1)
        except Exception:
            continue
        guides.append({"elem": ce, "axis": axis, "perp": perp,
                       "p0": p0, "p1": p1})
    return guides


def dimension_along_interior_guides(all_elems, guides, dims_to_adjust):
    """Create an interior dimension along each interior guide line, in the
    guide's own direction and over its own length (_interior_chain)."""
    created = 0
    del _AD_INT_SKIPPED[:]
    _seg_log(u"--- interior guides found: {} ---".format(len(guides)))
    seed_tol = mm_to_ft(30)

    def _is_seed(axis, perp):
        return any(abs(perp - s) <= seed_tol for s in _AD_INT_SEEDS.get(axis, []))

    # An axis is "active" if it has at least one guide the user moved/copied away
    # from the seed. Only then do we treat the leftover seed as a copy-template to
    # skip. If the user left the single seed where it is, it IS the request.
    moved_axes = set(g["axis"] for g in guides if not _is_seed(g["axis"], g["perp"]))

    # Lines already dimensioned, as (plan direction, offset along its normal).
    # The direction's sign is canonical so a guide drawn backwards still matches.
    done_lines = []
    same_dir_sin = math.sin(math.radians(0.5))
    for i, g in enumerate(guides):
        axis = g["axis"]
        perp = g["perp"]
        p0 = g.get("p0")
        p1 = g.get("p1")
        d = _unit2(p1 - p0) if p0 is not None and p1 is not None else None
        if d is None:
            continue
        if d.X < -1e-9 or (abs(d.X) <= 1e-9 and d.Y < 0):
            d = d.Negate()
            p0, p1 = p1, p0
        # A guide the user rotated is never a leftover seed.
        is_axis = abs(d.Y) < 1e-6 if axis == "x" else abs(d.X) < 1e-6
        if is_axis and _is_seed(axis, perp) and axis in moved_axes:
            _seg_log(u"int guide #{} axis={} perp_mm={} SKIPPED (leftover copy seed)".format(
                i + 1, axis, int(round(ft_to_mm(perp)))))
            continue
        # De-duplicate guides landing on the same line (e.g. a copy dropped on top
        # of another), so the same interior dimension is not created twice.
        n_perp = XYZ(-d.Y, d.X, 0)
        offset = _dot2(p0, n_perp)
        if any(abs(_cross2(d, dd)) <= same_dir_sin and abs(offset - oo) <= seed_tol
               for dd, oo in done_lines):
            _seg_log(u"int guide #{} axis={} perp_mm={} SKIPPED (duplicate line)".format(
                i + 1, axis, int(round(ft_to_mm(perp)))))
            continue
        done_lines.append((d, offset))
        seg_len = math.sqrt((p1.X - p0.X) ** 2 + (p1.Y - p0.Y) ** 2)
        _seg_log(u"int guide #{} axis={} perp_mm={} dir=({:.4f},{:.4f}) len_mm={}".format(
            i + 1, axis, int(round(ft_to_mm(perp))), d.X, d.Y,
            int(round(ft_to_mm(seg_len)))))
        created += _interior_chain(
            XYZ(p0.X, p0.Y, 0), d, seg_len, all_elems, dims_to_adjust,
            u"guide-{}".format(i + 1), p0.Z)
    return created


def make_building_chains(all_elems, dims_to_adjust):
    """
    No-grid fallback.  Creates two chains per axis:
    - Layer 2 (OFFSET_2_MM): all exterior face positions — facade detail
    - Layer 3 (OFFSET_3_MM): only the two outer faces — overall building span
    Both are placed on the south/west side of the building.
    Returns total number of dimensions created.
    """
    created = 0

    for axis in ("x", "y"):
        faces = _find_exterior_face_refs(all_elems, axis)
        if len(faces) < 2:
            # fallback: use all faces
            faces = []
            for ei in all_elems:
                ref_lo, ref_hi, c_lo, c_hi = get_faces(ei["element"], axis)
                if ref_lo is None:
                    continue
                faces.append((ref_lo, c_lo))
                faces.append((ref_hi, c_hi))
        if len(faces) < 2:
            continue

        faces.sort(key=lambda x: x[1])
        tol = mm_to_ft(1)
        deduped = [faces[0]]
        for ref, coord in faces[1:]:
            if abs(coord - deduped[-1][1]) > tol:
                deduped.append((ref, coord))
        if len(deduped) < 2:
            continue

        c_min = deduped[0][1]
        c_max = deduped[-1][1]

        if axis == "x":
            perp_base = min(ei["min_y"] for ei in all_elems)
        else:
            perp_base = min(ei["min_x"] for ei in all_elems)

        # --- Layer 2: all exterior face positions ---
        off2 = mm_to_ft(OFFSET_2_MM)
        refs2 = [r for r, _ in deduped]
        if axis == "x":
            p0 = XYZ(c_min, perp_base - off2, 0)
            p1 = XYZ(c_max, perp_base - off2, 0)
        else:
            p0 = XYZ(perp_base - off2, c_min, 0)
            p1 = XYZ(perp_base - off2, c_max, 0)
        if DEBUG:
            output.print_md(u"🔗 layer2 axis={}: {} refs, perp={:.0f}mm".format(
                axis, len(refs2), ft_to_mm(perp_base - off2)))
        dim2 = make_dim(refs2, p0, p1, "layer2-" + axis)
        if dim2:
            dims_to_adjust.append(dim2)
            created += 1

        # --- Layer 3: overall building span ---
        off3 = mm_to_ft(OFFSET_3_MM)
        refs3 = [deduped[0][0], deduped[-1][0]]
        if axis == "x":
            p0 = XYZ(c_min, perp_base - off3, 0)
            p1 = XYZ(c_max, perp_base - off3, 0)
        else:
            p0 = XYZ(perp_base - off3, c_min, 0)
            p1 = XYZ(perp_base - off3, c_max, 0)
        if DEBUG:
            output.print_md(u"🔗 layer3 axis={}: perp={:.0f}mm".format(
                axis, ft_to_mm(perp_base - off3)))
        dim3 = make_dim(refs3, p0, p1, "layer3-" + axis)
        if dim3:
            dims_to_adjust.append(dim3)
            created += 1

    return created


def dim_along_axis(ei, axis, grids_perpendicular, grids_parallel, all_elems, dims_to_adjust, forced_side=None,
                   occupied_zones=None):
    elem = ei["element"]
    created = 0

    elem_name = elem.Name if hasattr(elem, "Name") else "?"
    if DEBUG:
        output.print_md(u"---")
        output.print_md(u"### {} (id={}) axis={}  cat={}".format(
            elem_name, elem.Id.IntegerValue, axis, ei["category"]))
        output.print_md(u"   bbox: X[{:.0f}..{:.0f}] Y[{:.0f}..{:.0f}] mm".format(
            ft_to_mm(ei["min_x"]), ft_to_mm(ei["max_x"]),
            ft_to_mm(ei["min_y"]), ft_to_mm(ei["max_y"])))

    ref_lo, ref_hi, c_lo, c_hi = get_faces(elem, axis)
    if ref_lo is None:
        if DEBUG:
            output.print_md(u"   ⏭ Skipped — no faces found")
        return 0

    if axis == "x":
        perp_lo = ei["min_y"]
        perp_hi = ei["max_y"]
    else:
        perp_lo = ei["min_x"]
        perp_hi = ei["max_x"]

    side = _pick_side(ei, axis, grids_parallel, forced_side)

    off1 = mm_to_ft(OFFSET_1_MM)
    off2 = mm_to_ft(OFFSET_2_MM)

    if side < 0:
        line_row1 = perp_lo - off1
        line_row2 = perp_lo - off2
    else:
        line_row1 = perp_hi + off1
        line_row2 = perp_hi + off2

    best_grid, best_dist_ft = _find_nearest_grid(ei, axis, grids_perpendicular)

    if DEBUG:
        if best_grid:
            output.print_md(u"   🎯 Nearest grid: **{}** (dist={:.0f}mm), coord={:.0f}mm".format(
                best_grid["name"], ft_to_mm(best_dist_ft), ft_to_mm(best_grid["coord_ft"])))
        else:
            output.print_md(u"   ⚠ No suitable grid found")

    if best_grid is None or ft_to_mm(best_dist_ft) > MAX_SNAP_DIST_MM:
        if DEBUG:
            output.print_md(u"   → Overall only (no grid / too far)")
        dim_g = _dim_overall(ref_lo, ref_hi, c_lo, c_hi, axis, line_row1)
        if dim_g:
            dims_to_adjust.append(dim_g)
            created += 1
        return created

    grid_coord = best_grid["coord_ft"]
    grid_ref = get_grid_ref(best_grid["element"])
    if grid_ref is None:
        if DEBUG:
            output.print_md(u"   ❌ Failed to get Reference for grid {}".format(best_grid["name"]))
        dim_g = _dim_overall(ref_lo, ref_hi, c_lo, c_hi, axis, line_row1)
        if dim_g:
            dims_to_adjust.append(dim_g)
            created += 1
        return created

    tol_zero = mm_to_ft(ZERO_TOL_MM)
    tol_inter = mm_to_ft(INTERSECT_TOL_MM)

    intersects = (c_lo - tol_inter) < grid_coord < (c_hi + tol_inter)

    if DEBUG:
        output.print_md(u"   face_lo={:.0f}mm, face_hi={:.0f}mm, grid={:.0f}mm, intersects={}".format(
            ft_to_mm(c_lo), ft_to_mm(c_hi), ft_to_mm(grid_coord), intersects))
        output.print_md(u"   side={}, line_row1={:.0f}mm, line_row2={:.0f}mm".format(
            side, ft_to_mm(line_row1), ft_to_mm(line_row2)))

    if intersects:
        d_lo = abs(c_lo - grid_coord)
        d_hi = abs(c_hi - grid_coord)

        is_on_lo = d_lo <= tol_zero
        is_on_hi = d_hi <= tol_zero

        if DEBUG:
            output.print_md(u"   → INTERSECTS: d_lo={:.0f}mm, d_hi={:.0f}mm, on_lo={}, on_hi={}".format(
                ft_to_mm(d_lo), ft_to_mm(d_hi), is_on_lo, is_on_hi))

        if is_on_lo or is_on_hi:
            refs_snap = [grid_ref]
            if not is_on_lo:
                refs_snap.append(ref_lo)
            if not is_on_hi:
                refs_snap.append(ref_hi)

            if occupied_zones is not None:
                line_row1 = _adjust_perp_for_collisions(
                    axis, c_lo, c_hi, line_row1, side, occupied_zones, grid_coord)

            p0, p1 = _line_pts(c_lo, c_hi, axis, line_row1, grid_coord)
            dim1 = make_dim(refs_snap, p0, p1, "on-edge")
            if dim1:
                dims_to_adjust.append(dim1)
                created += 1
                if occupied_zones is not None:
                    _register_zone(axis, c_lo, c_hi, line_row1, occupied_zones, grid_coord)
        else:
            refs_snap = [ref_lo, grid_ref, ref_hi]

            if occupied_zones is not None:
                line_row1 = _adjust_perp_for_collisions(
                    axis, c_lo, c_hi, line_row1, side, occupied_zones, grid_coord)

            p0, p1 = _line_pts(c_lo, c_hi, axis, line_row1, grid_coord)
            dim1 = make_dim(refs_snap, p0, p1, "inside-EGE")
            if dim1:
                dims_to_adjust.append(dim1)
                created += 1
                if occupied_zones is not None:
                    _register_zone(axis, c_lo, c_hi, line_row1, occupied_zones, grid_coord)

            min_gap = mm_to_ft(OFFSET_2_MM - OFFSET_1_MM)
            if side < 0:
                line_row2 = min(line_row1 - min_gap, line_row2)
            else:
                line_row2 = max(line_row1 + min_gap, line_row2)
            if occupied_zones is not None:
                line_row2 = _adjust_perp_for_collisions(
                    axis, c_lo, c_hi, line_row2, side, occupied_zones)

            dim_g = _dim_overall(ref_lo, ref_hi, c_lo, c_hi, axis, line_row2)
            if dim_g:
                dims_to_adjust.append(dim_g)
                created += 1
                if occupied_zones is not None:
                    _register_zone(axis, c_lo, c_hi, line_row2, occupied_zones)

    else:
        if DEBUG:
            output.print_md(u"   → OUTSIDE: chain G->E->E")
        refs_chain = [grid_ref, ref_lo, ref_hi]

        span_min = min(c_lo, c_hi, grid_coord)
        span_max = max(c_lo, c_hi, grid_coord)

        if occupied_zones is not None:
            line_row1 = _adjust_perp_for_collisions(
                axis, span_min, span_max, line_row1, side, occupied_zones)

        safe_line_row1 = _avoid_collision(
            ei, line_row1, span_min, span_max,
            axis, side, all_elems or []
        )

        p0, p1 = _line_pts(c_lo, c_hi, axis, safe_line_row1, grid_coord)
        dim_chain = make_dim(refs_chain, p0, p1, "outside-GEE")
        if dim_chain:
            dims_to_adjust.append(dim_chain)
            created += 1
            if occupied_zones is not None:
                _register_zone(axis, span_min, span_max, safe_line_row1, occupied_zones)

    return created


def _dim_overall(ref_lo, ref_hi, c_lo, c_hi, axis, perp_pos):
    p0, p1 = _line_pts(c_lo, c_hi, axis, perp_pos)
    return make_dim([ref_lo, ref_hi], p0, p1, "overall")


def _line_pts(coord_lo, coord_hi, axis, perp_pos, grid_coord=None):
    lo = min(coord_lo, coord_hi)
    hi = max(coord_lo, coord_hi)
    if grid_coord is not None:
        lo = min(lo, grid_coord)
        hi = max(hi, grid_coord)

    if axis == "x":
        return XYZ(lo, perp_pos, 0), XYZ(hi, perp_pos, 0)
    else:
        return XYZ(perp_pos, lo, 0), XYZ(perp_pos, hi, 0)


def _pick_side(ei, axis, grids_parallel, forced_side=None):
    if forced_side is not None:
        if DEBUG:
            output.print_md(u"   📍 _pick_side axis={}: forced side={}".format(axis, forced_side))
        return forced_side

    if not grids_parallel:
        return -1

    if axis == "x":
        elem_center = ei["cy"]
    else:
        elem_center = ei["cx"]

    best_grid = None
    best_d = None
    best_sign = 0
    for g in grids_parallel:
        d = g["coord_ft"] - elem_center
        abs_d = abs(d)
        if best_d is None or abs_d < best_d:
            best_d = abs_d
            best_grid = g
            best_sign = d

    if best_grid is None:
        return -1

    side = -1 if best_sign < 0 else +1
    if DEBUG:
        output.print_md(u"   📍 _pick_side axis={}: parallel grid **{}** ({:.0f}mm), center={:.0f}mm → side={}".format(
            axis, best_grid["name"], ft_to_mm(best_grid["coord_ft"]),
            ft_to_mm(elem_center), side))
    return side


def _find_nearest_grid(ei, axis, grids):
    if axis == "x":
        elem_center = ei["cx"]
    else:
        elem_center = ei["cy"]
    best = None
    best_d = None
    for g in grids:
        d = abs(elem_center - g["coord_ft"])
        if best_d is None or d < best_d:
            best_d = d
            best = g
    if DEBUG:
        output.print_md(u"   🔎 _find_nearest_grid axis={}: {} grids available, center={:.0f}mm".format(
            axis, len(grids), ft_to_mm(elem_center)))
    if best_d is None:
        return None, None
    return best, best_d


def _avoid_collision(ei, perp_pos, coord_lo, coord_hi, axis, side, all_elems):
    margin = mm_to_ft(200)
    my_id = ei["element"].Id.IntegerValue
    lo = min(coord_lo, coord_hi)
    hi = max(coord_lo, coord_hi)

    for other in all_elems:
        if other["element"].Id.IntegerValue == my_id:
            continue

        if axis == "x":
            if other["max_x"] < lo or other["min_x"] > hi:
                continue
            if other["min_y"] - margin < perp_pos < other["max_y"] + margin:
                if side < 0:
                    perp_pos = min(perp_pos, other["min_y"] - margin)
                else:
                    perp_pos = max(perp_pos, other["max_y"] + margin)
        else:
            if other["max_y"] < lo or other["min_y"] > hi:
                continue
            if other["min_x"] - margin < perp_pos < other["max_x"] + margin:
                if side < 0:
                    perp_pos = min(perp_pos, other["min_x"] - margin)
                else:
                    perp_pos = max(perp_pos, other["max_x"] + margin)

    return perp_pos


COLLISION_SHIFT_MM = 300
COLLISION_MAX_PASSES = 3


def _make_zone(axis, coord_lo, coord_hi, perp_pos, height_ft=None):
    """Creates a rectangular zone for dimension collision checking."""
    if height_ft is None:
        height_ft = mm_to_ft(200)
    lo = min(coord_lo, coord_hi)
    hi = max(coord_lo, coord_hi)
    if axis == "x":
        return (lo, perp_pos - height_ft, hi, perp_pos + height_ft)
    else:
        return (perp_pos - height_ft, lo, perp_pos + height_ft, hi)


def _zone_overlaps(zone, occupied):
    """Checks if zone intersects with any of the occupied zones."""
    for oz in occupied:
        if zone[2] <= oz[0] or oz[2] <= zone[0]:
            continue
        if zone[3] <= oz[1] or oz[3] <= zone[1]:
            continue
        return True
    return False


def _adjust_perp_for_collisions(axis, coord_lo, coord_hi, perp_pos, side, occupied, grid_coord=None):
    """Shifts perp_pos until the dimension zone no longer overlaps with occupied zones."""
    lo = min(coord_lo, coord_hi)
    hi = max(coord_lo, coord_hi)
    if grid_coord is not None:
        lo = min(lo, grid_coord)
        hi = max(hi, grid_coord)

    shift = mm_to_ft(COLLISION_SHIFT_MM)
    original_perp = perp_pos
    for attempt in range(COLLISION_MAX_PASSES):
        zone = _make_zone(axis, lo, hi, perp_pos)
        if not _zone_overlaps(zone, occupied):
            break
        if DEBUG:
            output.print_md(u"   ⚠ COLLISION pass {}: perp={:.0f}mm overlaps, shifting by {}mm".format(
                attempt + 1, ft_to_mm(perp_pos), COLLISION_SHIFT_MM * (1 if side > 0 else -1)))
        perp_pos += shift * side
    if DEBUG and perp_pos != original_perp:
        output.print_md(u"   ↔ SHIFTED: {:.0f}mm → {:.0f}mm".format(
            ft_to_mm(original_perp), ft_to_mm(perp_pos)))
    return perp_pos


def _register_zone(axis, coord_lo, coord_hi, perp_pos, occupied, grid_coord=None):
    """Registers an occupied zone after a dimension is created."""
    lo = min(coord_lo, coord_hi)
    hi = max(coord_lo, coord_hi)
    if grid_coord is not None:
        lo = min(lo, grid_coord)
        hi = max(hi, grid_coord)
    zone = _make_zone(axis, lo, hi, perp_pos)
    occupied.append(zone)


def _grid_chain_exists(grids_sorted, measure_axis):
    """Checks if a dimension chain between the given grids already exists."""
    grid_ids = set()
    for g in grids_sorted:
        grid_ids.add(g["element"].Id.IntegerValue)

    if len(grid_ids) < 2:
        return False

    try:
        dims_on_view = FilteredElementCollector(doc, view.Id).OfClass(Dimension).ToElements()
    except Exception:
        return False

    for dim in dims_on_view:
        try:
            refs = dim.References
            if refs is None or refs.Size < 2:
                continue

            dim_ref_ids = set()
            for ref in refs:
                eid = ref.ElementId.IntegerValue
                dim_ref_ids.add(eid)

            if grid_ids.issubset(dim_ref_ids):
                if DEBUG:
                    output.print_md(u"   ⏭ Grid chain already exists (dim id={})".format(
                        dim.Id.IntegerValue))
                return True
        except Exception:
            continue

    return False


def make_grid_chain(grids_sorted, measure_axis, offset_mm):
    """Creates a dimension chain between grids."""
    if len(grids_sorted) < 2:
        return 0

    if _grid_chain_exists(grids_sorted, measure_axis):
        return 0

    refs = []
    for g in grids_sorted:
        r = get_grid_ref(g["element"])
        if r:
            refs.append(r)
    if len(refs) < 2:
        return 0

    bubble_coord, bubble_side = _get_bubble_baseline(grids_sorted, measure_axis)
    existing_offset_ft = _find_existing_grid_dim_offset(grids_sorted, measure_axis, bubble_side)

    off = mm_to_ft(offset_mm)

    if bubble_side > 0:
        base = max(bubble_coord, existing_offset_ft) if existing_offset_ft is not None else bubble_coord
        perp = base + off
    else:
        base = min(bubble_coord, existing_offset_ft) if existing_offset_ft is not None else bubble_coord
        perp = base - off

    if measure_axis == "x":
        p0 = XYZ(grids_sorted[0]["coord_ft"], perp, 0)
        p1 = XYZ(grids_sorted[-1]["coord_ft"], perp, 0)
    else:
        p0 = XYZ(perp, grids_sorted[0]["coord_ft"], 0)
        p1 = XYZ(perp, grids_sorted[-1]["coord_ft"], 0)

    if DEBUG:
        output.print_md(u"   📏 chain {}: perp={:.0f}mm, bubble_side={}, base={:.0f}mm (exist={})".format(
            measure_axis, ft_to_mm(perp), bubble_side, ft_to_mm(bubble_coord),
            u"{:.0f}mm".format(ft_to_mm(existing_offset_ft)) if existing_offset_ft is not None else "none"))

    ra = ReferenceArray()
    for r in refs:
        ra.Append(r)
    try:
        dim = doc.Create.NewDimension(view, Line.CreateBound(p0, p1), ra)
        return 1 if dim else 0
    except Exception as e:
        if DEBUG:
            output.print_md(u"⚠ chain: {}".format(str(e)))
        return 0


def _get_bubble_baseline(grids_sorted, measure_axis):
    """Determines the bubble-end coordinate and shift direction."""
    bubble_coords = []
    non_bubble_coords = []

    for g in grids_sorted:
        be = g.get("bubble_end", "p0")
        bp = g[be]
        nbp = g["p1"] if be == "p0" else g["p0"]

        if measure_axis == "x":
            bubble_coords.append(bp.Y)
            non_bubble_coords.append(nbp.Y)
        else:
            bubble_coords.append(bp.X)
            non_bubble_coords.append(nbp.X)

    avg_bubble = sum(bubble_coords) / len(bubble_coords)
    avg_non_bubble = sum(non_bubble_coords) / len(non_bubble_coords)

    if avg_bubble > avg_non_bubble:
        bubble_edge = max(bubble_coords)
        return bubble_edge, -1
    else:
        bubble_edge = min(bubble_coords)
        return bubble_edge, +1


def _find_existing_grid_dim_offset(grids_sorted, measure_axis, side=1):
    """Finds the position of existing grid dimension chains to avoid overlap."""
    grid_ids = set(g["element"].Id.IntegerValue for g in grids_sorted)

    try:
        dims_on_view = FilteredElementCollector(doc, view.Id).OfClass(Dimension).ToElements()
    except Exception:
        return None

    best_perp = None

    for dim in dims_on_view:
        try:
            refs = dim.References
            if refs is None or refs.Size < 2:
                continue

            match_count = 0
            for ref in refs:
                if ref.ElementId.IntegerValue in grid_ids:
                    match_count += 1

            if match_count < 2:
                continue

            crv = dim.Curve
            if crv and isinstance(crv, Line):
                if measure_axis == "x":
                    if side > 0:
                        perp = max(crv.GetEndPoint(0).Y, crv.GetEndPoint(1).Y)
                        if best_perp is None or perp > best_perp:
                            best_perp = perp
                    else:
                        perp = min(crv.GetEndPoint(0).Y, crv.GetEndPoint(1).Y)
                        if best_perp is None or perp < best_perp:
                            best_perp = perp
                else:
                    if side > 0:
                        perp = max(crv.GetEndPoint(0).X, crv.GetEndPoint(1).X)
                        if best_perp is None or perp > best_perp:
                            best_perp = perp
                    else:
                        perp = min(crv.GetEndPoint(0).X, crv.GetEndPoint(1).X)
                        if best_perp is None or perp < best_perp:
                            best_perp = perp
        except Exception:
            continue

    return best_perp


def place_all_guides(notify=True):
    """Auto-detect exterior walls and place every guide line: 3 exterior tiers
    on all 4 sides + one horizontal and one vertical interior guide. With
    ``notify`` the user is told to adjust the guides and re-run; when called as
    part of the one-run path it stays silent. Returns (n_ext, n_int) or None on
    failure."""
    # NB: the log is reset in main(), before the style picker runs -- resetting
    # here would throw away everything the picker recorded.
    _glog(u"=== place_all_guides ===")
    _reset_hosted_openings_cache()
    _reset_wall_openings_cache()
    _reset_protrusion_cache()
    all_elems = collect_walls_in_view()
    _glog(u"walls in view: {}".format(len(all_elems)))
    if not all_elems:
        forms.alert(u"No walls found in this view.", title=__title__)
        return None

    ext_wall_ids = _compute_exterior_wall_ids(all_elems)
    _glog(u"exterior wall ids: {}".format(len(ext_wall_ids)))
    _diag_dump_model(all_elems, ext_wall_ids)

    # Clear any leftover guides from a previous run, then place the exterior
    # ones. Committed on its own so they are visible while the user clicks the
    # interior positions -- and because PickPoint cannot run inside an open
    # transaction.
    stale = _find_guide_lines() + _find_interior_guides()
    _glog(u"stale guides cleared: {}".format(len(stale)))
    t = Transaction(doc, u"AutoDimension exterior guides")
    t.Start()
    try:
        if stale:
            _delete_guides(stale)
        n_ext = create_exterior_guides(all_elems, ext_wall_ids)
        t.Commit()
    except Exception as e:
        t.RollBack()
        _glog(u"guide creation EXCEPTION: {}".format(str(e)))
        forms.alert(u"Failed to create guide lines:\n{}".format(str(e)),
                    title=__title__)
        return None

    # Now the interior guides. Interactive placement draws each line as it is
    # clicked and runs its own per-line transactions, so nothing may be open
    # here (PickPoint refuses to run inside a transaction).
    n_int = 0
    if INTERACTIVE_INTERIOR_GUIDES:
        try:
            n_int = pick_and_create_interior_guides(all_elems)
        except Exception as e:
            _glog(u"interior pick EXCEPTION: {}".format(str(e)))
            n_int = 0
    else:
        t = Transaction(doc, u"AutoDimension interior guides")
        t.Start()
        try:
            n_int = create_interior_guides(all_elems)
            t.Commit()
        except Exception as e:
            t.RollBack()
            _glog(u"interior guide EXCEPTION: {}".format(str(e)))
            n_int = 0
    _glog(u"guides created: ext={} int={}".format(n_ext, n_int))

    if notify:
        forms.alert(
            u"Placed {} exterior guide lines (3 tiers x 4 sides) and {} interior "
            u"guide lines (1 horizontal + 1 vertical).\n\n"
            u"Move or copy the guides where you want dimensions, then run "
            u"AutoDimension 1 again to create the dimensions.".format(
                n_ext, n_int),
            title=__title__)
    return (n_ext, n_int)


def create_all_dimensions(notify=True):
    """Read the guide lines and build exterior + interior dimensions along them,
    then delete the guides. Runs as an ordinary command, so the transaction
    context is always valid (no modeless / ExternalEvent)."""
    if not isinstance(view, ViewPlan):
        forms.alert(u"Please open a plan view.", title=__title__)
        return

    _reset_hosted_openings_cache()
    _reset_wall_openings_cache()
    _reset_protrusion_cache()
    all_elems = collect_walls_in_view()
    ext_guides = _find_guide_lines()
    int_guides = _find_interior_guides()
    if not ext_guides and not int_guides:
        forms.alert(u"No guide lines found. Run AutoDimension 1 to place "
                    u"guides first.", title=__title__)
        return

    ext_wall_ids = _compute_exterior_wall_ids(all_elems)
    fh = DimFailureSwallower()
    t = Transaction(doc, u"AutoDimension create")
    opts = t.GetFailureHandlingOptions()
    opts.SetFailuresPreprocessor(fh)
    t.SetFailureHandlingOptions(opts)
    t.Start()
    try:
        global _AD_DIM_TYPE_ID
        # Project units first: the dimension type is then told to follow them.
        _ensure_cm_project_units()
        _AD_DIM_TYPE_ID = _autodim_dim_type_id()
        # Remove this tool's dimensions/notes from earlier runs so strings don't
        # stack (leaves the user's own and grid dimensions untouched).
        _delete_previous_autodim()
        dims = []
        n_ext = 0
        n_int = 0
        if ext_guides:
            n_ext = dimension_along_guides(
                all_elems, ext_wall_ids, ext_guides, dims)
        if int_guides:
            n_int = dimension_along_interior_guides(all_elems, int_guides, dims)
        if ANNOTATE_OPENING_HEIGHTS:
            annotate_opening_heights(all_elems, ext_wall_ids)
        _delete_guides(ext_guides + int_guides)
        doc.Regenerate()
        for d in dims:
            _displace_small_texts(d)
        # Purge the AUTODIM_* line styles so they don't accumulate in the model.
        _purge_guide_line_styles()
        t.Commit()
    except Exception as e:
        t.RollBack()
        forms.alert(u"Error creating dimensions:\n{}".format(str(e)),
                    title=__title__)
        return

    if notify:
        msg = u"Created {} exterior + {} interior dimensions.".format(
            n_ext, n_int)
        if _AD_INT_SKIPPED:
            msg += u"\n\n{} interior guide(s) made no dimension:".format(
                len(_AD_INT_SKIPPED))
            for label, reason in _AD_INT_SKIPPED:
                msg += u"\n  {}: {}".format(label, reason)
        forms.alert(msg, title=__title__)


def _cleanup_guides_only():
    """Delete all guide lines and purge their styles without dimensioning
    (the Cancel path). Runs in its own transaction."""
    guides = _find_guide_lines() + _find_interior_guides()
    if not guides:
        return
    t = Transaction(doc, u"AutoDimension cancel")
    t.Start()
    try:
        _delete_guides(guides)
        _purge_guide_line_styles()
        t.Commit()
    except Exception:
        t.RollBack()


# ---------------------------------------------------------------------------
# One-run modeless flow: place guides -> floating window waits while the user
# adjusts them -> button creates the dimensions. Revit API calls from a modeless
# window must run in a valid context, so the button only sets a request flag and
# Revit's own Idling event (always an active context) does the transaction on the
# next tick. Needs __persistentengine__ so the handler survives past main().
# ---------------------------------------------------------------------------

_AD_WINDOW = None
_AD_REQUEST = None          # None | "create" | "cancel"
_AD_IDLING_HOOKED = False
_AD_IDLING_DELEGATE = None  # the ONE delegate object used for both += and -=


def _ad_uiapp():
    from pyrevit import HOST_APP
    return HOST_APP.uiapp


def _ad_idling_delegate():
    """The single .NET delegate wrapping _on_idling.

    IronPython builds a NEW delegate every time a Python function is handed to
    a .NET event, so `Idling -= _on_idling` would not match what `+=` added and
    would silently remove nothing -- while the caller believes it unsubscribed
    and subscribes again, stacking handlers that all run the request. (pyRevit's
    own revit/events.py has the same shape: remove_handler wants back the exact
    object add_handler returned.) Building it once and reusing it is what makes
    unsubscribing actually work.
    """
    global _AD_IDLING_DELEGATE
    if _AD_IDLING_DELEGATE is None:
        from pyrevit import framework
        from Autodesk.Revit.UI.Events import IdlingEventArgs
        _AD_IDLING_DELEGATE = framework.EventHandler[IdlingEventArgs](_on_idling)
    return _AD_IDLING_DELEGATE


def _on_idling(sender, args):
    """Runs on every Revit idle tick; does work only when a button set a
    request. Idling is a valid context for a transaction."""
    global _AD_REQUEST, _AD_WINDOW
    req = _AD_REQUEST
    if req is None:
        return
    _AD_REQUEST = None  # consume before doing work, so it runs once
    try:
        if req == u"cancel":
            _cleanup_guides_only()
        else:
            create_all_dimensions(notify=False)
    except Exception as ex:
        try:
            forms.alert(u"Error creating dimensions:\n{}".format(str(ex)),
                        title=__title__)
        except Exception:
            pass
    try:
        if _AD_WINDOW is not None:
            _AD_WINDOW.Close()
    except Exception:
        pass
    _AD_WINDOW = None


def _hook_idling():
    """Subscribe to Idling for this run of the window."""
    global _AD_IDLING_HOOKED
    if _AD_IDLING_HOOKED:
        return
    _ad_uiapp().Idling += _ad_idling_delegate()
    _AD_IDLING_HOOKED = True


def _unhook_idling():
    """Unsubscribe from Idling so Revit can settle again.

    A live Idling subscription keeps Revit's message loop spinning and the
    screen flickering (הבהוב); with __persistentengine__ it used to outlive the
    window, so the flicker only stopped on a pyRevit reload. Called from the
    window's Closed event -- i.e. on the WPF dispatcher, NOT from inside
    _on_idling: mutating the subscription while Revit is dispatching that very
    event is what crashed Revit on Create Dimensions once already.
    """
    global _AD_IDLING_HOOKED
    if not _AD_IDLING_HOOKED:
        return
    _AD_IDLING_HOOKED = False  # clear first: never leave it stuck armed
    try:
        _ad_uiapp().Idling -= _ad_idling_delegate()
    except Exception:
        pass


class AutoDimWindow(forms.WPFWindow):
    """Modeless floating window with Create Dimensions / Cancel buttons. The
    buttons only set a request flag -- the Idling handler does the model work."""

    def __init__(self, xaml_path):
        forms.WPFWindow.__init__(self, xaml_path)
        self.Closed += self.on_closed

    def on_closed(self, sender, args):
        """The run is over -- let Revit settle so the screen stops flickering.

        The unhook is QUEUED on the WPF dispatcher rather than done here: when
        the dimensions finish, _on_idling calls Close(), so this handler runs
        inside Revit's dispatch of Idling, and unsubscribing there crashes
        Revit. BeginInvoke runs it once that stack has unwound. Closing with the
        X arrives on the dispatcher anyway, so both paths behave the same.
        """
        global _AD_WINDOW, _AD_REQUEST
        _AD_REQUEST = None
        _AD_WINDOW = None
        try:
            from System import Action
            self.Dispatcher.BeginInvoke(Action(_unhook_idling))
        except Exception:
            # Worst case the subscription stays and the flicker persists --
            # never let this take the window (or Revit) down with it.
            pass

    def _request(self, action, busy_text):
        global _AD_REQUEST
        try:
            self.status.Text = busy_text
        except Exception:
            pass
        _AD_REQUEST = action

    def create_click(self, sender, args):
        self._request(u"create", u"Creating dimensions...")

    def cancel_click(self, sender, args):
        self._request(u"cancel", u"Removing guides...")


def _open_modeless_window():
    """Show the modeless window and arm the Idling handler. Returns True on
    success."""
    global _AD_WINDOW
    try:
        _hook_idling()
        xaml_path = os.path.join(os.path.dirname(__file__), u"AutoDimWindow.xaml")
        win = AutoDimWindow(xaml_path)
        _AD_WINDOW = win
        if _AD_BASE_TYPE_NAME:
            try:
                win.status.Text = u"{}\n\nStyle: {}".format(
                    win.status.Text, _AD_BASE_TYPE_NAME)
            except Exception:
                pass
        win.show()
        return True
    except Exception as ex:
        try:
            output.print_md(u"modeless window failed: {}".format(str(ex)))
        except Exception:
            pass
        return False


def main():
    """One-run floating-window flow: place the bold-red guide lines, then open a
    modeless window that waits while the user moves/copies the guides. Clicking
    Create Dimensions builds the dimensions and deletes the guides."""
    if not isinstance(view, ViewPlan):
        forms.alert(u"Please open a plan view.", title=__title__)
        return

    # If the window is already open, don't disturb the guides being adjusted --
    # just bring it forward. If it was closed via the X, start a fresh cycle.
    global _AD_WINDOW
    if _AD_WINDOW is not None:
        still_open = False
        try:
            still_open = bool(_AD_WINDOW.IsVisible)
        except Exception:
            still_open = False
        if still_open:
            try:
                _AD_WINDOW.Activate()
            except Exception:
                pass
            return
        _AD_WINDOW = None

    # Ask for the dimension style first: it needs a plain command context with
    # no transaction open, and cancelling here should cost the user nothing.
    # The log is reset here rather than in place_all_guides so the picker's own
    # diagnostics survive.
    _glog_reset()
    _glog(u"=== AutoDimension 2 run ===")
    if not pick_dim_style():
        return

    placed = place_all_guides(notify=False)
    if placed is None:
        return
    n_ext, n_int = placed

    if not _open_modeless_window():
        # Window unavailable: leave the guides in place (don't delete them).
        forms.alert(
            u"Placed {} exterior + {} interior guide lines, but the floating "
            u"button could not open. Reload pyRevit and run AutoDimension 1 "
            u"again.".format(n_ext, n_int),
            title=__title__)


if __name__ == "__main__":
    main()
