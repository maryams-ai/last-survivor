"""Browser stand-in for the small part of Panda3D that last_survivor.py uses.

The game file runs unchanged under Pyodide. This module keeps the scene graph in
Python and sends only what changed each frame to the WebGL renderer (web/engine.js).
"""
import json
import math
import sys
import types
from array import array

js = None                                   # the renderer; set by install()
_ids = iter(range(1, 10 ** 9)).__next__
dirty = {}                                  # node -> None, in creation order
removed = []


# ---- vectors ----------------------------------------------------------------
class Vec3:
    __slots__ = ("x", "y", "z")

    def __init__(self, x=0.0, y=0.0, z=0.0):
        self.x, self.y, self.z = x, y, z

    def __iter__(self):
        return iter((self.x, self.y, self.z))

    def __getitem__(self, k):
        return (self.x, self.y, self.z)[k]

    def __len__(self):
        return 3

    def __add__(self, o):
        return Vec3(self.x + o.x, self.y + o.y, self.z + o.z)

    def __sub__(self, o):
        return Vec3(self.x - o.x, self.y - o.y, self.z - o.z)

    def __mul__(self, k):
        return Vec3(self.x * k, self.y * k, self.z * k)

    def __neg__(self):
        return Vec3(-self.x, -self.y, -self.z)

    def __eq__(self, o):
        return isinstance(o, Vec3) and abs(self.x - o.x) + abs(self.y - o.y) + abs(self.z - o.z) < 1e-6

    __hash__ = None

    def dot(self, o):
        return self.x * o.x + self.y * o.y + self.z * o.z

    def cross(self, o):
        return Vec3(self.y * o.z - self.z * o.y, self.z * o.x - self.x * o.z, self.x * o.y - self.y * o.x)

    def length(self):
        return math.sqrt(self.dot(self))

    def normalize(self):
        d = self.length()
        if d > 0:
            self.x, self.y, self.z = self.x / d, self.y / d, self.z / d
        return d > 0


class Vec4(tuple):
    def __new__(cls, *a):
        return tuple.__new__(cls, a)


class Point2:
    def __init__(self, x=0.0, y=0.0):
        self.x, self.y = x, y


class PTA_LVecBase4f:
    @staticmethod
    def emptyArray(n):
        return [Vec4(0, 0, 0, 0)] * n


def _rot(h, p, r):
    """Panda order: roll about Y, then pitch about X, then heading about Z (column vectors)."""
    h, p, r = math.radians(h), math.radians(p), math.radians(r)
    ch, sh, cp, sp, cr, sr = math.cos(h), math.sin(h), math.cos(p), math.sin(p), math.cos(r), math.sin(r)
    return ((ch * cr - sh * sp * sr, -sh * cp, ch * sr + sh * sp * cr),
            (sh * cr + ch * sp * sr, ch * cp, sh * sr - ch * sp * cr),
            (-cp * sr, sp, cp * cr))


# ---- scene graph ------------------------------------------------------------
class Mesh:
    """A vertex buffer on the GPU; freed when the last node using it is gone."""

    def __init__(self, v, i, lines=False):
        self.id = _ids()
        js.mesh(self.id, v, i, lines)

    def __del__(self):
        js.freeMesh(self.id)


class NodePath:
    HIDDEN, ALPHA, TWOSIDED = 1, 2, 4

    def __init__(self, name="node"):
        self.id, self.name, self.parent, self.children = _ids(), name, None, []
        self.pos, self.hpr, self.scale = (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (1.0, 1.0, 1.0)
        self.color, self.cs, self.flags = (1, 1, 1, 1), (1, 1, 1, 1), 0
        self.mesh = self.content = self.shader = self.tex = None
        dirty[self] = None

    # structure
    def attachNewNode(self, what):
        n = NodePath(what if isinstance(what, str) else what.name)
        if not isinstance(what, str):
            what.attached(n)
        n.reparentTo(self)
        return n

    def reparentTo(self, p):
        if self.parent:
            self.parent.children.remove(self)
        self.parent = p
        p.children.append(self)
        dirty[self] = None

    def copyTo(self, p):
        n = NodePath(self.name)
        for k in ("pos", "hpr", "scale", "color", "cs", "flags", "mesh"):
            setattr(n, k, getattr(self, k))
        n.reparentTo(p)
        for c in self.children:
            c.copyTo(n)
        return n

    def _drop(self):
        dirty.pop(self, None)
        for c in self.children:
            c._drop()
        self.children, self.parent, self.mesh, self.content = [], None, None, None

    def removeNode(self):
        if self.parent:
            self.parent.children.remove(self)
        removed.append(self.id)
        self._drop()

    def node(self):
        return self

    def removeAllChildren(self):
        for c in self.children[:]:
            c.removeNode()

    def findAllMatches(self, path):
        found = [self]
        for part in path.split("/"):
            found = [c for n in found for c in n.children if c.name == part]
        return found

    def find(self, path):
        return self.findAllMatches(path)[0]

    # transform
    def _set(self, attr, v):
        if getattr(self, attr) != v:
            setattr(self, attr, v)
            dirty[self] = None

    def setPos(self, x, y=None, z=None):
        self._set("pos", (x, y, z) if y is not None else tuple(x))

    def setX(self, v): self._set("pos", (v, self.pos[1], self.pos[2]))
    def setZ(self, v): self._set("pos", (self.pos[0], self.pos[1], v))
    def getZ(self): return self.pos[2]
    def setHpr(self, h, p, r): self._set("hpr", (h, p, r))
    def setH(self, v): self._set("hpr", (v % 360.0, self.hpr[1], self.hpr[2]))
    def setP(self, v): self._set("hpr", (self.hpr[0], v, self.hpr[2]))
    def setR(self, v): self._set("hpr", (self.hpr[0], self.hpr[1], v))
    def getH(self): return self.hpr[0]
    def getP(self): return self.hpr[1]

    def setScale(self, x, y=None, z=None):
        self._set("scale", (x, x, x) if y is None else (x, y, z))

    def setSx(self, v): self._set("scale", (v, self.scale[1], self.scale[2]))

    def getPos(self, other=None):
        x, y, z = self.pos
        p = self.parent if other is not None else None
        while p is not None and p is not other:         # the game only asks for this under unrotated parents
            x, y, z, p = x + p.pos[0], y + p.pos[1], z + p.pos[2], p.parent
        return Vec3(x, y, z)

    def lookAt(self, x, y=None, z=None):
        t = Vec3(x, y, z) if y is not None else x
        d = t - Vec3(*self.pos)
        self.setHpr(math.degrees(math.atan2(-d.x, d.y)), math.degrees(math.atan2(d.z, math.hypot(d.x, d.y))), 0)

    def getRelativePoint(self, other, p):
        """World point in this camera's space (self.cam sits at the origin of self.camera)."""
        c = self.parent
        d, m = p - Vec3(*c.pos), _rot(*c.hpr)
        return Vec3(*(m[0][k] * d.x + m[1][k] * d.y + m[2][k] * d.z for k in range(3)))

    # look
    def _flag(self, f, on):
        self._set("flags", self.flags | f if on else self.flags & ~f)

    def show(self): self._flag(1, False)
    def hide(self): self._flag(1, True)
    def isHidden(self): return bool(self.flags & 1)
    def setTransparency(self, _): self._flag(2, True)
    def setTwoSided(self, on): self._flag(4, on)
    def setColor(self, r, g, b, a=1): self._set("color", (r, g, b, a))
    def setColorScale(self, r, g, b, a=1): self._set("cs", (r, g, b, a))
    def setAlphaScale(self, a): self._set("cs", (*self.cs[:3], a))

    def setShader(self, s):
        self.shader = s.name
        js.shader(self.id, s.name)

    def setTexture(self, t, _=0):
        js.cardImage(self.id, t.data, t.w, t.h)

    def setTexScale(self, _, u, v): self._tex(0, u, v)
    def setTexOffset(self, _, u, v): self._tex(2, u, v)

    def _tex(self, k, u, v):
        t = list(self.tex or (1, 1, 0, 0))
        t[k:k + 2] = u, v
        if t != self.tex:
            self.tex = t
            js.cardWindow(self.id, *t)

    def setShaderInput(self, name, value):
        if name == "hmap":
            js.heightMap(value.data, value.w, value.h)

    def setShaderInputs(self, **kw):
        for k, v in kw.items():
            code = _uniform(k)
            if isinstance(v, (int, float)):
                uniforms.extend((code, 1, v))
            elif isinstance(v, Vec3):
                uniforms.extend((code, 3, v.x, v.y, v.z))
            else:
                uniforms.extend((code, 24))
                for q in v:
                    uniforms.extend(q)

    def _nothing(self, *a):
        pass
    setBillboardPointEye = setDepthTest = setDepthWrite = setBin = setLightOff = _nothing


uniforms, _codes = array("d"), {}


def _uniform(name):
    if name not in _codes:
        _codes[name] = len(_codes)
        js.uniformName(_codes[name], name)
    return _codes[name]


# ---- things that are attached to nodes -----------------------------------------
class _Rows(bytearray):
    width = 48

    def uncleanSetNumRows(self, n):
        self.extend(bytes(n * self.width))


class _Index(_Rows):
    width = 4


class GeomVertexData:
    def __init__(self, *a): self.rows = _Rows()
    def uncleanSetNumRows(self, n): self.rows.uncleanSetNumRows(n)
    def modifyArray(self, _): return self.rows


class GeomTriangles:
    def __init__(self, *a): self.index = _Index()
    def setIndexType(self, _): pass
    def modifyVertices(self): return self.index


class Geom:
    UHStatic = 0
    def __init__(self, data): self.data = data
    def addPrimitive(self, t): self.tri = t


class GeomNode:
    def __init__(self, name): self.name, self.geom = name, None
    def addGeom(self, g): self.geom = g

    def attached(self, n):
        if self.geom:
            n.mesh = Mesh(self.geom.data.rows, self.geom.tri.index)


class LineSegs:
    def __init__(self): self.v, self.col, self.at = array("f"), (1, 1, 1, 1), None
    def setThickness(self, _): pass
    def setColor(self, *c): self.col = c
    def moveTo(self, *p): self.at = p

    def drawTo(self, *p):
        for q in (self.at, p):
            self.v.extend((*q, 0, 0, 0, *self.col, 0, 0))
        self.at = p

    def create(self): return self
    name = "lines"

    def attached(self, n):
        if self.v:
            n.mesh = Mesh(bytearray(self.v.tobytes()), bytearray(), True)


class CardMaker:
    def __init__(self, name): self.name = name
    def setFrame(self, *f): self.frame = f
    def generate(self): return self
    def attached(self, n): js.card(n.id, *self.frame)


class TextNode:
    ALeft, ARight, ACenter = 0, 1, 2

    def __init__(self, name):
        self.name, self.n, self.p = name, None, dict(t="", bold=False, align=0, col=(1, 1, 1, 1), wrap=0)

    def attached(self, n):
        self.n = n
        self._push()

    def _put(self, k, v):
        if self.p.get(k) != v:
            self.p[k] = v
            self._push()

    def _push(self):
        if self.n:
            js.text(self.n.id, json.dumps(self.p))

    def setText(self, t): self._put("t", t)
    def setFont(self, f): self._put("bold", f.bold)
    def setAlign(self, a): self._put("align", a)
    def setTextColor(self, *c): self._put("col", c)
    def setShadow(self, *_): self._put("shadow", True)
    def setShadowColor(self, *_): pass
    def setWordwrap(self, w): self._put("wrap", w)
    def setCardAsMargin(self, *m): self._put("margin", m)
    def setCardColor(self, *c): self._put("card", c)


class Texture:
    TUnsignedByte = FRed = FRgba = 0
    def __init__(self, name=""): self.data = None
    def setup2dTexture(self, w, h, *_): self.w, self.h = w, h
    def setRamImage(self, data): self.data = data
    def _nothing(self, *a): pass
    setMagfilter = setMinfilter = setWrapU = setWrapV = _nothing


class Shader:
    SL_GLSL = 0
    @staticmethod
    def make(_, vert, frag):
        s = Shader()
        s.name = "sky" if "zenith" in frag else "post" if "uniform sampler2D scene" in frag else "world"
        js.program(s.name, vert, frag)
        return s


class Filename:
    def __init__(self, p): self.p = p
    @staticmethod
    def fromOsSpecific(p): return Filename(p)
    def exists(self): return True
    def getFullpath(self): return self.p


class _Font:
    def __init__(self, path): self.bold = "segoeuib" in path
    def setPixelsPerUnit(self, _): pass


class _Sound:
    def __init__(self, name):
        self.name, self.loop, self.v, self.b, self.r = name, False, 1.0, 0.0, 1.0

    def setLoop(self, on): self.loop = on
    def setBalance(self, b): self.b = b
    def setPlayRate(self, r): self.r = r

    def setVolume(self, v):
        if self.loop and abs(v - self.v) > 0.004 or self.loop and v == 0 != self.v:
            js.loop(self.name, v)
            self.v = v
        elif not self.loop:
            self.v = v

    def play(self):
        if not self.loop:
            js.play(self.name, self.v, self.b, self.r)


class _Loader:
    def loadFont(self, p): return _Font(p)
    def loadSfx(self, f): return _Sound(f.p.replace("\\", "/").split("/")[-1][:-4])


# ---- window, input and main loop ---------------------------------------------------
class KeyboardButton:
    asciiKey = staticmethod(lambda k: k)
    up, down = staticmethod(lambda: "arrow_up"), staticmethod(lambda: "arrow_down")
    left, right = staticmethod(lambda: "arrow_left"), staticmethod(lambda: "arrow_right")
    shift, control = staticmethod(lambda: "shift"), staticmethod(lambda: "control")


class MouseButton:
    one = staticmethod(lambda: "mouse1")


class WindowProperties:
    hidden = False
    def setCursorHidden(self, on): self.hidden = on


class _Window:
    """Relative mouse movement is reported as an offset from the window centre."""
    dx = dy = 0.0
    size = (1280, 720)
    def getXSize(self): return self.size[0]
    def getYSize(self): return self.size[1]
    def movePointer(self, *_): self.dx = self.dy = 0.0
    def getPointer(self, _): return self
    def getX(self): return self.size[0] // 2 + self.dx
    def getY(self): return self.size[1] // 2 + self.dy
    def getProperties(self): return self
    def getForeground(self): return True
    def requestProperties(self, p): js.wantMouse(p.hidden)


class _Keys(set):
    def isButtonDown(self, k): return k in self
    def setModifierButtons(self, _): pass
    def node(self): return self


class _Lens:
    fov, aspect = 72.0, 16 / 9
    def setFov(self, f): self.fov = f
    def setNearFar(self, *_): pass

    def project(self, p, out):
        if p.y <= 0.08:
            return False
        t = math.tan(math.radians(self.fov / 2))
        out.x, out.y = p.x / (p.y * t), p.z / (p.y * t) * self.aspect
        return abs(out.x) <= 1 and abs(out.y) <= 1


class ShowBase:
    def __init__(self, windowType=None):
        global base
        base = self
        self.render, self.aspect2d = NodePath("render"), NodePath("aspect2d")
        self.camera = self.render.attachNewNode("camera")
        self.cam = self.camera.attachNewNode("cam")
        js.roots(self.render.id, self.aspect2d.id, self.camera.id)
        self.win, self.camLens, self.loader = _Window(), _Lens(), _Loader()
        self.mouseWatcherNode = _Keys()
        self.buttonThrowers = [self.mouseWatcherNode]
        self.graphicsEngine = self.clock = self.taskMgr = self
        self.events, self.dt, self.cont = {}, 0.0, None

    def disableMouse(self): pass
    def setBackgroundColor(self, *_): pass
    def renderFrame(self): pass
    def getDt(self): return self.dt
    def add(self, fn, _): self.loop_fn = fn
    def getAspectRatio(self): return self.camLens.aspect
    def accept(self, k, fn): self.events[k] = fn
    def ignore(self, k): self.events.pop(k, None)
    def userExit(self): js.quit()


class FilterManager:
    def __init__(self, *_): pass
    def renderSceneInto(self, colortex=None): return NodePath("post")


base = None


# ---- called from JavaScript ------------------------------------------------------------
def key(name, down):
    if down:
        base.mouseWatcherNode.add(name)
        if name in base.events:
            base.events[name]()
    else:
        base.mouseWatcherNode.discard(name)


def look(dx, dy):
    base.win.dx += dx
    base.win.dy += dy


def resize(w, h):
    base.win.size, base.camLens.aspect = (w, h), w / h
    if "aspectRatioChanged" in base.events:
        base.events["aspectRatioChanged"]()


def flush():
    if removed:
        js.remove(array("d", removed))
        removed.clear()
    if dirty:
        out = array("d")
        for n in dirty:
            out.extend((n.id, n.parent.id if n.parent else 0, n.flags, *n.pos, *n.hpr, *n.scale,
                        *n.color, *n.cs, n.mesh.id if n.mesh else 0))
        dirty.clear()
        js.nodes(out)
    if uniforms:
        js.uniforms(uniforms)
        del uniforms[:]


def tick(dt):
    base.dt = dt
    base.loop_fn(base)
    flush()
    return base.mode


def install(renderer):
    """Register this module under the Panda3D names that the game imports."""
    global js
    js = renderer
    me = globals()
    core = types.ModuleType("panda3d.core")
    for k in ("CardMaker Filename Geom GeomNode GeomTriangles GeomVertexData KeyboardButton LineSegs MouseButton NodePath Point2 "
              "PTA_LVecBase4f Shader TextNode Texture Vec3 Vec4 WindowProperties").split():
        setattr(core, k, me[k])
    core.Point3 = Vec3

    class Anything:                                     # constants and formats that the browser does not need
        def __init__(self, *a): pass
        def __getattr__(self, k): return Anything()
        def __call__(self, *a): return self
    for k in "AntialiasAttrib GeomEnums GeomVertexArrayFormat GeomVertexFormat InternalName ModifierButtons SamplerState TransparencyAttrib TextureStage".split():
        setattr(core, k, Anything())
    core.loadPrcFileData = lambda *a: None
    for name in ("panda3d", "direct", "direct.showbase", "direct.filter"):
        sys.modules[name] = types.ModuleType(name)
    sys.modules["panda3d.core"] = core
    for name, cls in (("direct.showbase.ShowBase", ShowBase), ("direct.filter.FilterManager", FilterManager)):
        sys.modules[name] = m = types.ModuleType(name)
        setattr(m, name.split(".")[-1], cls)
