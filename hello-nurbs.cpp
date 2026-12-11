#define VK_USE_PLATFORM_XCB_KHR
#include <vulkan/vulkan.hpp>
#include <xcb/xcb.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

constexpr uint32_t kInitialWidth = 800;
constexpr uint32_t kInitialHeight = 600;
constexpr std::size_t kMaxFramesInFlight = 2;
constexpr xcb_keycode_t kEscapeKeycode = 9;

constexpr long double kPiLD = 3.14159265358979323846264338327950288L;
constexpr long double kDefaultYaw = 0.0L;
constexpr long double kDefaultPitch = 0.0L;
constexpr long double kDefaultDistanceLD = 2.65L;
constexpr long double kZoomStepExponent = 0.25L;
constexpr long double kMinZoomExponent = -300.0L;
constexpr long double kMaxZoomExponent = 54.0L;
constexpr long double kClipMargin = 1.02L;

constexpr uint32_t kX11KeyEscape = 0xff1b;
constexpr uint32_t kX11KeySpace = 0x0020;
constexpr uint32_t kX11KeyLeft = 0xff51;
constexpr uint32_t kX11KeyUp = 0xff52;
constexpr uint32_t kX11KeyRight = 0xff53;
constexpr uint32_t kX11KeyDown = 0xff54;
constexpr uint32_t kX11KeyPageUp = 0xff55;
constexpr uint32_t kX11KeyPageDown = 0xff56;
constexpr uint32_t kX11KeyPlus = 0x002b;
constexpr uint32_t kX11KeyEqual = 0x003d;
constexpr uint32_t kX11KeyMinus = 0x002d;
constexpr uint32_t kX11KeyKpAdd = 0xffab;
constexpr uint32_t kX11KeyKpSubtract = 0xffad;
constexpr uint32_t kX11KeyA = 0x0061;
constexpr uint32_t kX11KeyAUpper = 0x0041;
constexpr uint32_t kX11KeyD = 0x0064;
constexpr uint32_t kX11KeyDUpper = 0x0044;
constexpr uint32_t kX11KeyF = 0x0066;
constexpr uint32_t kX11KeyFUpper = 0x0046;
constexpr uint32_t kX11KeyG = 0x0067;
constexpr uint32_t kX11KeyGUpper = 0x0047;
constexpr uint32_t kX11KeyR = 0x0072;
constexpr uint32_t kX11KeyRUpper = 0x0052;
constexpr uint32_t kX11KeyS = 0x0073;
constexpr uint32_t kX11KeySUpper = 0x0053;
constexpr uint32_t kX11KeyT = 0x0074;
constexpr uint32_t kX11KeyTUpper = 0x0054;
constexpr uint32_t kX11KeyW = 0x0077;
constexpr uint32_t kX11KeyWUpper = 0x0057;
constexpr uint32_t kX11KeyZ = 0x007a;
constexpr uint32_t kX11KeyZUpper = 0x005a;

constexpr uint32_t kMaxTriangleVertices = 16384;
constexpr uint32_t kMaxLetterVertices = 16384;
constexpr uint32_t kMaxSceneVertices = kMaxTriangleVertices + kMaxLetterVertices;

constexpr double kMaxAdaptiveTriEdgePx = 48.0;
constexpr int kMaxAdaptiveTriDepth = 7;
constexpr int kUniformTriDepth = 3;

constexpr int kAdaptiveInitialSpans = 8;
constexpr int kAdaptiveMaxDepth = 18;
constexpr int kUniformSamplesPerCurve = 16;

struct Mat4 {
    std::array<float, 16> m{};
};

Mat4 makeIdentityMat4() {
    Mat4 out{};
    out.m[0] = 1.0f;
    out.m[5] = 1.0f;
    out.m[10] = 1.0f;
    out.m[15] = 1.0f;
    return out;
}

struct Vec3LD {
    long double x = 0.0L;
    long double y = 0.0L;
    long double z = 0.0L;
};

Vec3LD operator+(const Vec3LD& a, const Vec3LD& b) {
    return {a.x + b.x, a.y + b.y, a.z + b.z};
}

Vec3LD operator-(const Vec3LD& a, const Vec3LD& b) {
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}

Vec3LD operator*(const Vec3LD& v, long double s) {
    return {v.x * s, v.y * s, v.z * s};
}

long double dotLD(const Vec3LD& a, const Vec3LD& b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

Vec3LD crossLD(const Vec3LD& a, const Vec3LD& b) {
    return {
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x
    };
}

Vec3LD normalizeLD(const Vec3LD& v) {
    const long double lenSq = dotLD(v, v);
    if (lenSq <= 1e-24L) {
        return {0.0L, 1.0L, 0.0L};
    }
    const long double invLen = 1.0L / std::sqrt(lenSq);
    return {v.x * invLen, v.y * invLen, v.z * invLen};
}

constexpr long double kTriangleZ = 0.2L;
constexpr long double kLetterZ = 0.6L;
constexpr std::array<std::array<long double, 3>, 3> kTriangleLayout = {{
    {-0.20L, -0.55L, kTriangleZ},
    { 0.35L,  0.55L, kTriangleZ},
    {-0.75L,  0.55L, kTriangleZ}
}};

struct CameraState {
    long double yaw = kDefaultYaw;
    long double pitch = kDefaultPitch;
    long double zoomExponent = 0.0L;
    Vec3LD focus{};

    long double zoomScale() const {
        return std::exp2(zoomExponent);
    }
};

struct CameraBasis {
    Vec3LD focus{};
    Vec3LD right{};
    Vec3LD up{};
    Vec3LD forward{};
    long double xyScale = 1.0L;
    long double zScale = 1.0L;
    long double focalLen = 1.0L;
    long double aspect = 1.0L;
    long double zNear = 0.05L;
    long double zFar = 100.0L;
    uint32_t viewportWidth = kInitialWidth;
    uint32_t viewportHeight = kInitialHeight;
};

CameraBasis buildCameraBasis(const CameraState& cam, uint32_t width, uint32_t height) {
    CameraBasis b;
    b.focus = cam.focus;
    const long double cosYaw = std::cos(cam.yaw);
    const long double sinYaw = std::sin(cam.yaw);
    const long double cosPitch = std::cos(cam.pitch);
    const long double sinPitch = std::sin(cam.pitch);

    b.forward = {-cosPitch * sinYaw, -sinPitch, -cosPitch * cosYaw};
    b.right = {cosYaw, 0.0L, -sinYaw};
    b.up = {-sinPitch * sinYaw, cosPitch, -sinPitch * cosYaw};

    b.xyScale = cam.zoomScale();
    b.zScale = (b.xyScale <= 1.0L) ? b.xyScale : 1.0L;
    b.focalLen = 1.0L / std::tan(0.5L * 45.0L * (kPiLD / 180.0L));
    b.viewportWidth = std::max(1u, width);
    b.viewportHeight = std::max(1u, height);
    b.aspect = static_cast<long double>(b.viewportWidth) / static_cast<long double>(b.viewportHeight);
    return b;
}

struct ClipVertex {
    bool valid = true;
    long double x = 0.0L;
    long double y = 0.0L;
    long double z = 0.0L;
    std::array<float, 4> color{};
};

ClipVertex projectLayoutToClipNdc(
    long double lx,
    long double ly,
    long double lz,
    const std::array<float, 4>& color,
    const CameraBasis& cam
) {
    // Map original NDC layout (Y-down, Z in [0.2, 0.6]) into right-handed 3D world centered at Z=0.
    const Vec3LD world{lx, -ly, -lz + 0.4L};
    const Vec3LD d = world - cam.focus;
    const long double vx = dotLD(cam.right, d);
    const long double vy = dotLD(cam.up, d);
    const long double zView = -dotLD(cam.forward, d);

    const long double camZ = zView * cam.zScale - kDefaultDistanceLD;
    const long double clipW = -camZ;
    if (clipW <= cam.zNear) {
        return {false, 0.0L, 0.0L, 0.0L, color};
    }

    const long double ndcX = (vx * cam.xyScale * (cam.focalLen / cam.aspect)) / clipW;
    const long double ndcY = (vy * cam.xyScale * (-cam.focalLen)) / clipW;
    const long double depthSpan = cam.zNear - cam.zFar;
    const long double ndcZ =
        ((cam.zFar / depthSpan) * camZ + (cam.zNear * cam.zFar) / depthSpan) / clipW;
    return {true, ndcX, ndcY, ndcZ, color};
}

Vec3LD layoutToUnscaledCamera(long double lx, long double ly, long double lz, const CameraBasis& cam) {
    const Vec3LD world{lx, -ly, -lz + 0.4L};
    const Vec3LD d = world - cam.focus;
    return {
        dotLD(cam.right, d),
        dotLD(cam.up, d),
        -dotLD(cam.forward, d) - kDefaultDistanceLD
    };
}

struct PushConstants {
    std::array<float, 16> mvp{};
};

struct Vertex {
    std::array<float, 3> pos;
    std::array<float, 4> color;

    static vk::VertexInputBindingDescription getBindingDescription() {
        return vk::VertexInputBindingDescription(0, sizeof(Vertex), vk::VertexInputRate::eVertex);
    }

    static std::array<vk::VertexInputAttributeDescription, 2> getAttributeDescriptions() {
        return {{
            {0, 0, vk::Format::eR32G32B32Sfloat, static_cast<uint32_t>(offsetof(Vertex, pos))},
            {1, 0, vk::Format::eR32G32B32A32Sfloat, static_cast<uint32_t>(offsetof(Vertex, color))}
        }};
    }
};

std::array<float, 4> lerpColor(
    const std::array<float, 4>& a,
    const std::array<float, 4>& b,
    float t
) {
    return {
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
        a[3] + (b[3] - a[3]) * t
    };
}

struct SplineControlPoint {
    std::array<long double, 2> pos;
    long double weight = 1.0L;
};

int findKnotSpan(int numCtrlPts, int degree, long double u, const std::vector<long double>& knots) {
    const int n = numCtrlPts - 1;
    if (u >= knots[n + 1]) {
        return n;
    }
    if (u <= knots[degree]) {
        return degree;
    }

    int low = degree;
    int high = n + 1;
    int mid = (low + high) / 2;
    while (u < knots[mid] || u >= knots[mid + 1]) {
        if (u < knots[mid]) {
            high = mid;
        } else {
            low = mid;
        }
        mid = (low + high) / 2;
    }
    return mid;
}

std::vector<long double> computeBSplineBasis(
    int span,
    long double u,
    int degree,
    const std::vector<long double>& knots
) {
    // Cox-de Boor iterative evaluation (The NURBS Book, Algorithm A2.2).
    std::vector<long double> basis(static_cast<std::size_t>(degree + 1), 0.0L);
    std::vector<long double> left(static_cast<std::size_t>(degree + 1), 0.0L);
    std::vector<long double> right(static_cast<std::size_t>(degree + 1), 0.0L);

    basis[0] = 1.0L;
    for (int j = 1; j <= degree; ++j) {
        left[j] = u - knots[span + 1 - j];
        right[j] = knots[span + j] - u;
        long double saved = 0.0L;
        for (int r = 0; r < j; ++r) {
            const long double denom = right[r + 1] + left[j - r];
            const long double temp = (denom > 1e-18L) ? (basis[r] / denom) : 0.0L;
            basis[r] = saved + right[r + 1] * temp;
            saved = left[j - r] * temp;
        }
        basis[j] = saved;
    }
    return basis;
}

std::array<long double, 2> evaluateNurbsCurve2D(
    long double u,
    int degree,
    const std::vector<long double>& knots,
    const std::vector<SplineControlPoint>& controlPoints
) {
    const int numCtrlPts = static_cast<int>(controlPoints.size());
    const long double uc = std::clamp(u, knots[degree], knots[numCtrlPts]);
    const int span = findKnotSpan(numCtrlPts, degree, uc, knots);
    const std::vector<long double> basis = computeBSplineBasis(span, uc, degree, knots);

    long double wx = 0.0L;
    long double wy = 0.0L;
    long double wSum = 0.0L;
    for (int k = 0; k <= degree; ++k) {
        const SplineControlPoint& cp = controlPoints[static_cast<std::size_t>(span - degree + k)];
        const long double w = basis[static_cast<std::size_t>(k)] * cp.weight;
        wx += cp.pos[0] * w;
        wy += cp.pos[1] * w;
        wSum += w;
    }
    if (std::abs(wSum) <= 1e-18L) {
        return {0.0L, 0.0L};
    }
    return {wx / wSum, wy / wSum};
}

struct NurbsCurve2D {
    int degree = 3;
    std::vector<long double> knots;
    std::vector<SplineControlPoint> controlPoints;
};

ClipVertex lerpClipVertex(const ClipVertex& a, const ClipVertex& b, long double t) {
    return {
        a.valid && b.valid,
        a.x + (b.x - a.x) * t,
        a.y + (b.y - a.y) * t,
        a.z + (b.z - a.z) * t,
        lerpColor(a.color, b.color, static_cast<float>(t))
    };
}

template <typename InsideFn, typename IntersectT>
std::vector<ClipVertex> clipPolygonAgainstEdge(
    const std::vector<ClipVertex>& input,
    InsideFn inside,
    IntersectT intersectT
) {
    std::vector<ClipVertex> output;
    if (input.empty()) {
        return output;
    }

    ClipVertex prev = input.back();
    bool prevInside = inside(prev);
    for (const ClipVertex& curr : input) {
        const bool currInside = inside(curr);
        if (currInside) {
            if (!prevInside) {
                output.push_back(lerpClipVertex(prev, curr, intersectT(prev, curr)));
            }
            output.push_back(curr);
        } else if (prevInside) {
            output.push_back(lerpClipVertex(prev, curr, intersectT(prev, curr)));
        }
        prev = curr;
        prevInside = currInside;
    }
    return output;
}

std::vector<ClipVertex> clipPolygonToViewport(
    std::vector<ClipVertex> poly,
    long double margin
) {
    poly = clipPolygonAgainstEdge(
        poly,
        [margin](const ClipVertex& v) { return v.x >= -margin; },
        [margin](const ClipVertex& a, const ClipVertex& b) {
            const long double denom = b.x - a.x;
            return (std::abs(denom) > 0.0L) ? ((-margin - a.x) / denom) : 0.0L;
        }
    );
    poly = clipPolygonAgainstEdge(
        poly,
        [margin](const ClipVertex& v) { return v.x <= margin; },
        [margin](const ClipVertex& a, const ClipVertex& b) {
            const long double denom = b.x - a.x;
            return (std::abs(denom) > 0.0L) ? ((margin - a.x) / denom) : 0.0L;
        }
    );
    poly = clipPolygonAgainstEdge(
        poly,
        [margin](const ClipVertex& v) { return v.y >= -margin; },
        [margin](const ClipVertex& a, const ClipVertex& b) {
            const long double denom = b.y - a.y;
            return (std::abs(denom) > 0.0L) ? ((-margin - a.y) / denom) : 0.0L;
        }
    );
    poly = clipPolygonAgainstEdge(
        poly,
        [margin](const ClipVertex& v) { return v.y <= margin; },
        [margin](const ClipVertex& a, const ClipVertex& b) {
            const long double denom = b.y - a.y;
            return (std::abs(denom) > 0.0L) ? ((margin - a.y) / denom) : 0.0L;
        }
    );
    return poly;
}

bool clipLineToViewport(
    const ClipVertex& a,
    const ClipVertex& b,
    long double margin,
    ClipVertex& outA,
    ClipVertex& outB
) {
    if (!a.valid || !b.valid) {
        return false;
    }
    long double t0 = 0.0L;
    long double t1 = 1.0L;
    const long double dx = b.x - a.x;
    const long double dy = b.y - a.y;

    auto clipTest = [&](long double p, long double q) -> bool {
        if (p == 0.0L) {
            return q >= 0.0L;
        }
        const long double r = q / p;
        if (p < 0.0L) {
            if (r > t1) {
                return false;
            }
            if (r > t0) {
                t0 = r;
            }
        } else {
            if (r < t0) {
                return false;
            }
            if (r < t1) {
                t1 = r;
            }
        }
        return true;
    };

    if (!clipTest(-dx, a.x + margin) ||
        !clipTest(dx, margin - a.x) ||
        !clipTest(-dy, a.y + margin) ||
        !clipTest(dy, margin - a.y)) {
        return false;
    }

    outA = lerpClipVertex(a, b, t0);
    outB = lerpClipVertex(a, b, t1);
    return true;
}

double edgeScreenLengthPx(const ClipVertex& a, const ClipVertex& b, const CameraBasis& cam) {
    const double dxPx = static_cast<double>(b.x - a.x) * 0.5 * static_cast<double>(cam.viewportWidth);
    const double dyPx = static_cast<double>(b.y - a.y) * 0.5 * static_cast<double>(cam.viewportHeight);
    return std::hypot(dxPx, dyPx);
}

void emitTriangle(
    std::vector<Vertex>& vertices,
    const ClipVertex& v0,
    const ClipVertex& v1,
    const ClipVertex& v2,
    std::size_t maxTotalVertices
) {
    if (vertices.size() + 3 > maxTotalVertices) {
        return;
    }
    vertices.push_back({{static_cast<float>(v0.x), static_cast<float>(v0.y), static_cast<float>(v0.z)}, v0.color});
    vertices.push_back({{static_cast<float>(v1.x), static_cast<float>(v1.y), static_cast<float>(v1.z)}, v1.color});
    vertices.push_back({{static_cast<float>(v2.x), static_cast<float>(v2.y), static_cast<float>(v2.z)}, v2.color});
}

void subdivideTriangleAdaptive(
    std::vector<Vertex>& vertices,
    const ClipVertex& v0,
    const ClipVertex& v1,
    const ClipVertex& v2,
    int depth,
    const CameraBasis& cam,
    std::size_t maxTotalVertices
) {
    const double e01 = edgeScreenLengthPx(v0, v1, cam);
    const double e12 = edgeScreenLengthPx(v1, v2, cam);
    const double e20 = edgeScreenLengthPx(v2, v0, cam);
    const double maxEdge = std::max({e01, e12, e20});

    if (depth < kMaxAdaptiveTriDepth &&
        maxEdge > kMaxAdaptiveTriEdgePx &&
        vertices.size() + 6 <= maxTotalVertices) {
        if (e01 >= e12 && e01 >= e20) {
            const ClipVertex mid = lerpClipVertex(v0, v1, 0.5L);
            subdivideTriangleAdaptive(vertices, v0, mid, v2, depth + 1, cam, maxTotalVertices);
            subdivideTriangleAdaptive(vertices, mid, v1, v2, depth + 1, cam, maxTotalVertices);
        } else if (e12 >= e01 && e12 >= e20) {
            const ClipVertex mid = lerpClipVertex(v1, v2, 0.5L);
            subdivideTriangleAdaptive(vertices, v0, v1, mid, depth + 1, cam, maxTotalVertices);
            subdivideTriangleAdaptive(vertices, v0, mid, v2, depth + 1, cam, maxTotalVertices);
        } else {
            const ClipVertex mid = lerpClipVertex(v2, v0, 0.5L);
            subdivideTriangleAdaptive(vertices, v0, v1, mid, depth + 1, cam, maxTotalVertices);
            subdivideTriangleAdaptive(vertices, mid, v1, v2, depth + 1, cam, maxTotalVertices);
        }
        return;
    }

    emitTriangle(vertices, v0, v1, v2, maxTotalVertices);
}

void subdivideTriangleUniform(
    std::vector<Vertex>& vertices,
    const ClipVertex& v0,
    const ClipVertex& v1,
    const ClipVertex& v2,
    int depth,
    std::size_t maxTotalVertices
) {
    if (depth < kUniformTriDepth) {
        const ClipVertex m01 = lerpClipVertex(v0, v1, 0.5L);
        const ClipVertex m12 = lerpClipVertex(v1, v2, 0.5L);
        const ClipVertex m20 = lerpClipVertex(v2, v0, 0.5L);
        subdivideTriangleUniform(vertices, v0, m01, m20, depth + 1, maxTotalVertices);
        subdivideTriangleUniform(vertices, m01, v1, m12, depth + 1, maxTotalVertices);
        subdivideTriangleUniform(vertices, m20, m12, v2, depth + 1, maxTotalVertices);
        subdivideTriangleUniform(vertices, m01, m12, m20, depth + 1, maxTotalVertices);
        return;
    }

    const std::vector<ClipVertex> clipped = clipPolygonToViewport({v0, v1, v2}, kClipMargin);
    for (std::size_t i = 1; i + 1 < clipped.size(); ++i) {
        emitTriangle(vertices, clipped[0], clipped[i], clipped[i + 1], maxTotalVertices);
    }
}

double pointToSegmentDist2D(double px, double py, double ax, double ay, double bx, double by) {
    const double dx = bx - ax;
    const double dy = by - ay;
    const double lenSq = dx * dx + dy * dy;
    if (lenSq <= 1e-12) {
        return std::hypot(px - ax, py - ay);
    }
    const double t = std::clamp(((px - ax) * dx + (py - ay) * dy) / lenSq, 0.0, 1.0);
    return std::hypot(px - (ax + t * dx), py - (ay + t * dy));
}

void emitClippedLine(
    std::vector<Vertex>& vertices,
    const ClipVertex& p0,
    const ClipVertex& p1,
    std::size_t maxTotalVertices
) {
    if (vertices.size() + 2 > maxTotalVertices) {
        return;
    }
    ClipVertex c0;
    ClipVertex c1;
    if (clipLineToViewport(p0, p1, kClipMargin, c0, c1)) {
        vertices.push_back({{static_cast<float>(c0.x), static_cast<float>(c0.y), static_cast<float>(c0.z)}, c0.color});
        vertices.push_back({{static_cast<float>(c1.x), static_cast<float>(c1.y), static_cast<float>(c1.z)}, c1.color});
    }
}

void subdivideAdaptiveSegment(
    std::vector<Vertex>& vertices,
    const NurbsCurve2D& curve,
    long double u0,
    long double u1,
    const ClipVertex& p0,
    const ClipVertex& p1,
    int depth,
    const CameraBasis& cam,
    long double z,
    long double yMin,
    long double yMax,
    const std::array<float, 4>& topColor,
    const std::array<float, 4>& bottomColor,
    std::size_t maxTotalVertices
) {
    if (vertices.size() + 2 > maxTotalVertices) {
        return;
    }

    auto colorAtY = [&](long double y) {
        const float t = static_cast<float>(std::clamp((y - yMin) / (yMax - yMin), 0.0L, 1.0L));
        return lerpColor(topColor, bottomColor, t);
    };

    const long double uMid = 0.5L * (u0 + u1);
    const std::array<long double, 2> rawMid =
        evaluateNurbsCurve2D(uMid, curve.degree, curve.knots, curve.controlPoints);
    const ClipVertex pMid = projectLayoutToClipNdc(rawMid[0], rawMid[1], z, colorAtY(rawMid[1]), cam);

    if (depth >= 3 && p0.valid && p1.valid && pMid.valid) {
        const long double minX = std::min({p0.x, p1.x, pMid.x});
        const long double maxX = std::max({p0.x, p1.x, pMid.x});
        const long double minY = std::min({p0.y, p1.y, pMid.y});
        const long double maxY = std::max({p0.y, p1.y, pMid.y});
        const long double pad = 0.35L * std::max(maxX - minX, maxY - minY);
        constexpr long double kPruneBound = 1.25L;
        if (maxX + pad < -kPruneBound || minX - pad > kPruneBound ||
            maxY + pad < -kPruneBound || minY - pad > kPruneBound) {
            return;
        }
    }

    bool shouldSubdivide = false;
    if (depth < kAdaptiveMaxDepth && vertices.size() + 4 <= maxTotalVertices) {
        if (p0.valid && p1.valid && pMid.valid) {
            constexpr double kMaxPixelError = 0.5;
            constexpr double kMaxScreenChordPx = 28.0;
            const double halfW = 0.5 * static_cast<double>(cam.viewportWidth);
            const double halfH = 0.5 * static_cast<double>(cam.viewportHeight);
            const double s0x = (static_cast<double>(p0.x) + 1.0) * halfW;
            const double s0y = (static_cast<double>(p0.y) + 1.0) * halfH;
            const double s1x = (static_cast<double>(p1.x) + 1.0) * halfW;
            const double s1y = (static_cast<double>(p1.y) + 1.0) * halfH;
            const double sMx = (static_cast<double>(pMid.x) + 1.0) * halfW;
            const double sMy = (static_cast<double>(pMid.y) + 1.0) * halfH;
            const double errPx = pointToSegmentDist2D(sMx, sMy, s0x, s0y, s1x, s1y);
            const double chordPx = std::hypot(s1x - s0x, s1y - s0y);
            shouldSubdivide = (errPx > kMaxPixelError) || (chordPx > kMaxScreenChordPx);
        } else {
            shouldSubdivide = (depth < 6);
        }
    }

    if (shouldSubdivide) {
        subdivideAdaptiveSegment(
            vertices, curve, u0, uMid, p0, pMid, depth + 1,
            cam, z, yMin, yMax, topColor, bottomColor, maxTotalVertices
        );
        subdivideAdaptiveSegment(
            vertices, curve, uMid, u1, pMid, p1, depth + 1,
            cam, z, yMin, yMax, topColor, bottomColor, maxTotalVertices
        );
        return;
    }

    emitClippedLine(vertices, p0, p1, maxTotalVertices);
}

void appendNurbsCurveAdaptive(
    std::vector<Vertex>& vertices,
    const NurbsCurve2D& curve,
    const CameraBasis& cam,
    long double z,
    long double yMin,
    long double yMax,
    const std::array<float, 4>& topColor,
    const std::array<float, 4>& bottomColor,
    std::size_t maxTotalVertices
) {
    const int numCtrlPts = static_cast<int>(curve.controlPoints.size());
    if (numCtrlPts <= curve.degree ||
        static_cast<int>(curve.knots.size()) != numCtrlPts + curve.degree + 1) {
        throw std::invalid_argument("Invalid NURBS curve parameters");
    }

    auto colorAtY = [&](long double y) {
        const float t = static_cast<float>(std::clamp((y - yMin) / (yMax - yMin), 0.0L, 1.0L));
        return lerpColor(topColor, bottomColor, t);
    };

    const long double uMin = curve.knots[curve.degree];
    const long double uMax = curve.knots[numCtrlPts];
    long double u0 = uMin;
    const std::array<long double, 2> raw0 =
        evaluateNurbsCurve2D(u0, curve.degree, curve.knots, curve.controlPoints);
    ClipVertex p0 = projectLayoutToClipNdc(raw0[0], raw0[1], z, colorAtY(raw0[1]), cam);

    std::array<ClipVertex, kAdaptiveInitialSpans + 1> samples{};
    samples[0] = p0;
    bool allValid = p0.valid;
    long double minX = p0.x;
    long double maxX = p0.x;
    long double minY = p0.y;
    long double maxY = p0.y;
    for (int i = 1; i <= kAdaptiveInitialSpans; ++i) {
        const long double u1 =
            uMin + (uMax - uMin) * (static_cast<long double>(i) / kAdaptiveInitialSpans);
        const std::array<long double, 2> raw1 =
            evaluateNurbsCurve2D(u1, curve.degree, curve.knots, curve.controlPoints);
        const ClipVertex p1 = projectLayoutToClipNdc(raw1[0], raw1[1], z, colorAtY(raw1[1]), cam);
        samples[static_cast<std::size_t>(i)] = p1;
        allValid = allValid && p1.valid;
        if (p1.valid) {
            minX = std::min(minX, p1.x);
            maxX = std::max(maxX, p1.x);
            minY = std::min(minY, p1.y);
            maxY = std::max(maxY, p1.y);
        }
    }

    if (allValid) {
        const double spanPx = std::hypot(
            static_cast<double>(maxX - minX) * 0.5 * static_cast<double>(cam.viewportWidth),
            static_cast<double>(maxY - minY) * 0.5 * static_cast<double>(cam.viewportHeight)
        );
        if (spanPx < 2.0) {
            emitClippedLine(
                vertices,
                samples[0],
                samples[static_cast<std::size_t>(kAdaptiveInitialSpans)],
                maxTotalVertices
            );
            return;
        }
    }

    for (int i = 1; i <= kAdaptiveInitialSpans; ++i) {
        const long double u1 =
            uMin + (uMax - uMin) * (static_cast<long double>(i) / kAdaptiveInitialSpans);
        const ClipVertex& p1 = samples[static_cast<std::size_t>(i)];
        subdivideAdaptiveSegment(
            vertices, curve, u0, u1, p0, p1, 0,
            cam, z, yMin, yMax, topColor, bottomColor, maxTotalVertices
        );
        u0 = u1;
        p0 = p1;
    }
}

void appendNurbsCurveUniform(
    std::vector<Vertex>& vertices,
    const NurbsCurve2D& curve,
    int sampleCount,
    const CameraBasis& cam,
    long double z,
    long double yMin,
    long double yMax,
    const std::array<float, 4>& topColor,
    const std::array<float, 4>& bottomColor,
    std::size_t maxTotalVertices
) {
    const int numCtrlPts = static_cast<int>(curve.controlPoints.size());
    if (numCtrlPts <= curve.degree || sampleCount < 1 ||
        static_cast<int>(curve.knots.size()) != numCtrlPts + curve.degree + 1) {
        throw std::invalid_argument("Invalid NURBS curve parameters");
    }

    auto colorAtY = [&](long double y) {
        const float t = static_cast<float>(std::clamp((y - yMin) / (yMax - yMin), 0.0L, 1.0L));
        return lerpColor(topColor, bottomColor, t);
    };

    const long double uMin = curve.knots[curve.degree];
    const long double uMax = curve.knots[numCtrlPts];
    const std::array<long double, 2> rawPrev =
        evaluateNurbsCurve2D(uMin, curve.degree, curve.knots, curve.controlPoints);
    ClipVertex prev = projectLayoutToClipNdc(rawPrev[0], rawPrev[1], z, colorAtY(rawPrev[1]), cam);
    for (int i = 1; i <= sampleCount; ++i) {
        const long double u =
            uMin + (uMax - uMin) * (static_cast<long double>(i) / sampleCount);
        const std::array<long double, 2> rawCurr =
            evaluateNurbsCurve2D(u, curve.degree, curve.knots, curve.controlPoints);
        const ClipVertex curr =
            projectLayoutToClipNdc(rawCurr[0], rawCurr[1], z, colorAtY(rawCurr[1]), cam);
        emitClippedLine(vertices, prev, curr, maxTotalVertices);
        prev = curr;
    }
}

std::vector<NurbsCurve2D> buildLetterSplineCurves() {
    const std::vector<long double> cubic4Knots = {0.0L, 0.0L, 0.0L, 0.0L, 1.0L, 1.0L, 1.0L, 1.0L};
    const std::vector<long double> cubic5Knots = {0.0L, 0.0L, 0.0L, 0.0L, 0.5L, 1.0L, 1.0L, 1.0L, 1.0L};

    return {
        // Letter "I": top bar, S-curve stem, bottom bar
        {3, cubic4Knots, {{{0.08L, -0.44L}, 1.0L}, {{0.22L, -0.55L}, 1.0L}, {{0.42L, -0.44L}, 1.0L}, {{0.56L, -0.52L}, 1.0L}}},
        {3, cubic4Knots, {{{0.32L, -0.49L}, 1.0L}, {{0.38L, -0.18L}, 1.0L}, {{0.26L,  0.18L}, 1.0L}, {{0.32L,  0.49L}, 1.0L}}},
        {3, cubic4Knots, {{{0.08L,  0.52L}, 1.0L}, {{0.22L,  0.44L}, 1.0L}, {{0.42L,  0.55L}, 1.0L}, {{0.56L,  0.44L}, 1.0L}}},
        // Letter "V": cubic NURBS curve with weighted apex
        {3, cubic5Knots, {{{0.61L, -0.50L}, 1.0L}, {{0.68L, -0.05L}, 1.0L}, {{0.78L,  0.56L}, 4.5L}, {{0.88L, -0.05L}, 1.0L}, {{0.95L, -0.50L}, 1.0L}}}
    };
}

struct SceneData {
    std::vector<Vertex> vertices;
    uint32_t triangleVertexCount = 0;
    uint32_t letterVertexCount = 0;
};

SceneData buildSceneVertices(
    const std::vector<NurbsCurve2D>& letterCurves,
    const std::array<long double, 2>& vertexALayout,
    bool adaptiveTessellation,
    const CameraBasis& cam
) {
    SceneData scene;
    scene.vertices.reserve(kMaxSceneVertices);

    // Front translucent triangle (z = 0.2, closer to the camera than the letters at yaw=0)
    constexpr float kTriangleAlpha = 0.95f;
    const ClipVertex tri0 = projectLayoutToClipNdc(
        kTriangleLayout[0][0], kTriangleLayout[0][1], kTriangleLayout[0][2],
        {1.0f, 0.0f, 0.0f, kTriangleAlpha}, cam
    );
    const ClipVertex tri1 = projectLayoutToClipNdc(
        kTriangleLayout[1][0], kTriangleLayout[1][1], kTriangleLayout[1][2],
        {0.0f, 1.0f, 0.0f, kTriangleAlpha}, cam
    );
    const ClipVertex tri2 = projectLayoutToClipNdc(
        kTriangleLayout[2][0], kTriangleLayout[2][1], kTriangleLayout[2][2],
        {0.0f, 0.0f, 1.0f, kTriangleAlpha}, cam
    );

    if (tri0.valid && tri1.valid && tri2.valid) {
        if (adaptiveTessellation) {
            const std::vector<ClipVertex> clippedTri = clipPolygonToViewport({tri0, tri1, tri2}, kClipMargin);
            for (std::size_t i = 1; i + 1 < clippedTri.size(); ++i) {
                subdivideTriangleAdaptive(
                    scene.vertices,
                    clippedTri[0], clippedTri[i], clippedTri[i + 1],
                    0, cam, kMaxTriangleVertices
                );
            }
        } else {
            subdivideTriangleUniform(scene.vertices, tri0, tri1, tri2, 0, kMaxTriangleVertices);
        }
    }
    scene.triangleVertexCount = static_cast<uint32_t>(scene.vertices.size());

    // NURBS/B-spline curves for letters "I" and "V" (z = 0.6)
    constexpr std::array<float, 4> kTopGold = {0.98f, 0.84f, 0.28f, 1.0f};
    constexpr std::array<float, 4> kBottomGold = {0.90f, 0.54f, 0.14f, 1.0f};
    const std::size_t maxSceneSize = scene.vertices.size() + kMaxLetterVertices;

    for (const NurbsCurve2D& curve : letterCurves) {
        if (adaptiveTessellation) {
            appendNurbsCurveAdaptive(
                scene.vertices, curve, cam,
                kLetterZ, -0.55L, 0.55L, kTopGold, kBottomGold, maxSceneSize
            );
        } else {
            appendNurbsCurveUniform(
                scene.vertices, curve, kUniformSamplesPerCurve, cam,
                kLetterZ, -0.55L, 0.55L, kTopGold, kBottomGold, maxSceneSize
            );
        }
    }

    // Diamond marker highlighting chosen vertex A of letter V
    constexpr long double kMarkerR = 0.035L;
    constexpr std::array<float, 4> kMarkerColor = {0.20f, 0.95f, 1.00f, 1.0f};
    const std::array<std::array<long double, 2>, 4> markerLoop = {{
        {vertexALayout[0],            vertexALayout[1] - kMarkerR},
        {vertexALayout[0] + kMarkerR, vertexALayout[1]},
        {vertexALayout[0],            vertexALayout[1] + kMarkerR},
        {vertexALayout[0] - kMarkerR, vertexALayout[1]}
    }};
    for (std::size_t i = 0; i < markerLoop.size(); ++i) {
        const auto& p0 = markerLoop[i];
        const auto& p1 = markerLoop[(i + 1) % markerLoop.size()];
        const ClipVertex c0 = projectLayoutToClipNdc(p0[0], p0[1], kLetterZ, kMarkerColor, cam);
        const ClipVertex c1 = projectLayoutToClipNdc(p1[0], p1[1], kLetterZ, kMarkerColor, cam);
        emitClippedLine(scene.vertices, c0, c1, maxSceneSize);
    }

    scene.letterVertexCount = static_cast<uint32_t>(scene.vertices.size()) - scene.triangleVertexCount;
    return scene;
}

struct QueueFamilyIndices {
    std::optional<uint32_t> graphicsFamily;
    std::optional<uint32_t> presentFamily;

    bool isComplete() const {
        return graphicsFamily.has_value() && presentFamily.has_value();
    }
};

struct SwapchainSupportDetails {
    vk::SurfaceCapabilitiesKHR capabilities;
    std::vector<vk::SurfaceFormatKHR> formats;
    std::vector<vk::PresentModeKHR> presentModes;
};

struct WindowEvents {
    bool quit = false;
    bool toggleAutoRotate = false;
    bool toggleAutoZoom = false;
    bool toggleAdaptive = false;
    bool toggleWireframe = false;
    bool resetCamera = false;
    long double yawDelta = 0.0L;
    long double pitchDelta = 0.0L;
    long double zoomSteps = 0.0L;
    int zoomCursorX = -1;
    int zoomCursorY = -1;
    int panDeltaPxX = 0;
    int panDeltaPxY = 0;
};

struct XcbWindow {
    xcb_connection_t* connection = nullptr;
    xcb_window_t window = XCB_NONE;
    xcb_atom_t wmProtocolsAtom = XCB_ATOM_NONE;
    xcb_atom_t wmDeleteWindowAtom = XCB_ATOM_NONE;
    uint32_t width = kInitialWidth;
    uint32_t height = kInitialHeight;
    bool shouldClose = false;
    bool framebufferResized = false;

    XcbWindow(uint32_t w, uint32_t h, const char* title) : width(w), height(h) {
        int screenNum = 0;
        connection = xcb_connect(nullptr, &screenNum);
        if (!connection || xcb_connection_has_error(connection)) {
            if (connection) {
                xcb_disconnect(connection);
                connection = nullptr;
            }
            throw std::runtime_error("Failed to connect to X11 server via XCB (check DISPLAY)");
        }

        const xcb_setup_t* setup = xcb_get_setup(connection);
        xcb_screen_iterator_t iter = xcb_setup_roots_iterator(setup);
        for (int i = 0; i < screenNum; ++i) {
            xcb_screen_next(&iter);
        }
        xcb_screen_t* screen = iter.data;
        if (!screen) {
            xcb_disconnect(connection);
            connection = nullptr;
            throw std::runtime_error("Failed to find XCB screen");
        }

        loadKeymap(setup);

        window = xcb_generate_id(connection);
        const uint32_t valueMask = XCB_CW_BACK_PIXEL | XCB_CW_EVENT_MASK;
        const uint32_t valueList[2] = {
            screen->black_pixel,
            XCB_EVENT_MASK_EXPOSURE |
            XCB_EVENT_MASK_KEY_PRESS |
            XCB_EVENT_MASK_BUTTON_PRESS |
            XCB_EVENT_MASK_BUTTON_RELEASE |
            XCB_EVENT_MASK_POINTER_MOTION |
            XCB_EVENT_MASK_STRUCTURE_NOTIFY
        };

        xcb_create_window(
            connection,
            XCB_COPY_FROM_PARENT,
            window,
            screen->root,
            0, 0,
            static_cast<uint16_t>(width),
            static_cast<uint16_t>(height),
            1,
            XCB_WINDOW_CLASS_INPUT_OUTPUT,
            screen->root_visual,
            valueMask,
            valueList
        );

        xcb_change_property(
            connection,
            XCB_PROP_MODE_REPLACE,
            window,
            XCB_ATOM_WM_NAME,
            XCB_ATOM_STRING,
            8,
            static_cast<uint32_t>(std::strlen(title)),
            title
        );

        wmProtocolsAtom = internAtom("WM_PROTOCOLS");
        wmDeleteWindowAtom = internAtom("WM_DELETE_WINDOW");
        if (wmProtocolsAtom != XCB_ATOM_NONE && wmDeleteWindowAtom != XCB_ATOM_NONE) {
            xcb_change_property(
                connection,
                XCB_PROP_MODE_REPLACE,
                window,
                wmProtocolsAtom,
                XCB_ATOM_ATOM,
                32,
                1,
                &wmDeleteWindowAtom
            );
        }

        xcb_map_window(connection, window);
        xcb_flush(connection);
    }

    ~XcbWindow() {
        if (connection) {
            if (window != XCB_NONE) {
                xcb_destroy_window(connection, window);
            }
            xcb_flush(connection);
            xcb_disconnect(connection);
        }
    }

    XcbWindow(const XcbWindow&) = delete;
    XcbWindow& operator=(const XcbWindow&) = delete;

    WindowEvents pollEvents() {
        WindowEvents events;
        while (xcb_generic_event_t* event = xcb_poll_for_event(connection)) {
            handleEvent(event, events);
            std::free(event);
        }
        if (xcb_connection_has_error(connection)) {
            shouldClose = true;
            events.quit = true;
        }
        return events;
    }

    WindowEvents waitEvents() {
        WindowEvents events;
        xcb_generic_event_t* event = xcb_wait_for_event(connection);
        if (!event) {
            shouldClose = true;
            events.quit = true;
            return events;
        }
        handleEvent(event, events);
        std::free(event);
        const WindowEvents more = pollEvents();
        events.quit = events.quit || more.quit;
        events.toggleAutoRotate = events.toggleAutoRotate || more.toggleAutoRotate;
        events.toggleAutoZoom = events.toggleAutoZoom || more.toggleAutoZoom;
        events.toggleAdaptive = events.toggleAdaptive || more.toggleAdaptive;
        events.toggleWireframe = events.toggleWireframe || more.toggleWireframe;
        events.resetCamera = events.resetCamera || more.resetCamera;
        events.yawDelta += more.yawDelta;
        events.pitchDelta += more.pitchDelta;
        events.zoomSteps += more.zoomSteps;
        if (more.zoomCursorX >= 0) {
            events.zoomCursorX = more.zoomCursorX;
            events.zoomCursorY = more.zoomCursorY;
        }
        events.panDeltaPxX += more.panDeltaPxX;
        events.panDeltaPxY += more.panDeltaPxY;
        return events;
    }

    void setTitle(const std::string& title) const {
        if (!connection || window == XCB_NONE) {
            return;
        }
        xcb_change_property(
            connection,
            XCB_PROP_MODE_REPLACE,
            window,
            XCB_ATOM_WM_NAME,
            XCB_ATOM_STRING,
            8,
            static_cast<uint32_t>(title.size()),
            title.c_str()
        );
        xcb_flush(connection);
    }

private:
    xcb_keycode_t minKeycode_ = 0;
    uint8_t keysymsPerKeycode_ = 0;
    std::vector<xcb_keysym_t> keysyms_;
    bool rotating_ = false;
    bool panning_ = false;
    int16_t lastMouseX_ = 0;
    int16_t lastMouseY_ = 0;

    void loadKeymap(const xcb_setup_t* setup) {
        minKeycode_ = setup->min_keycode;
        const uint8_t keycodeCount = static_cast<uint8_t>(setup->max_keycode - setup->min_keycode + 1);
        const xcb_get_keyboard_mapping_cookie_t cookie =
            xcb_get_keyboard_mapping(connection, minKeycode_, keycodeCount);
        xcb_get_keyboard_mapping_reply_t* reply =
            xcb_get_keyboard_mapping_reply(connection, cookie, nullptr);
        if (!reply) {
            return;
        }
        keysymsPerKeycode_ = reply->keysyms_per_keycode;
        const xcb_keysym_t* raw = xcb_get_keyboard_mapping_keysyms(reply);
        const int total = xcb_get_keyboard_mapping_keysyms_length(reply);
        keysyms_.assign(raw, raw + total);
        std::free(reply);
    }

    xcb_keysym_t lookupKeysym(xcb_keycode_t keycode) const {
        if (keysymsPerKeycode_ == 0 || keycode < minKeycode_) {
            return 0;
        }
        const std::size_t index =
            static_cast<std::size_t>(keycode - minKeycode_) * keysymsPerKeycode_;
        if (index >= keysyms_.size()) {
            return 0;
        }
        return keysyms_[index];
    }

    xcb_atom_t internAtom(const char* name) const {
        const xcb_intern_atom_cookie_t cookie = xcb_intern_atom(
            connection, 0, static_cast<uint16_t>(std::strlen(name)), name
        );
        xcb_intern_atom_reply_t* reply = xcb_intern_atom_reply(connection, cookie, nullptr);
        if (!reply) {
            return XCB_ATOM_NONE;
        }
        const xcb_atom_t atom = reply->atom;
        std::free(reply);
        return atom;
    }

    void handleEvent(const xcb_generic_event_t* event, WindowEvents& out) {
        const uint8_t responseType = event->response_type & ~0x80u;
        switch (responseType) {
            case XCB_CLIENT_MESSAGE: {
                const auto* cm = reinterpret_cast<const xcb_client_message_event_t*>(event);
                if (cm->data.data32[0] == wmDeleteWindowAtom) {
                    shouldClose = true;
                    out.quit = true;
                }
                break;
            }
            case XCB_DESTROY_NOTIFY: {
                shouldClose = true;
                out.quit = true;
                break;
            }
            case XCB_KEY_PRESS: {
                const auto* kp = reinterpret_cast<const xcb_key_press_event_t*>(event);
                const xcb_keysym_t sym = lookupKeysym(kp->detail);
                constexpr long double kOrbitStep = 0.08L;
                if (sym == kX11KeyEscape || kp->detail == kEscapeKeycode) {
                    shouldClose = true;
                    out.quit = true;
                } else if (sym == kX11KeyLeft || sym == kX11KeyA || sym == kX11KeyAUpper) {
                    out.yawDelta -= kOrbitStep;
                } else if (sym == kX11KeyRight || sym == kX11KeyD || sym == kX11KeyDUpper) {
                    out.yawDelta += kOrbitStep;
                } else if (sym == kX11KeyUp || sym == kX11KeyW || sym == kX11KeyWUpper) {
                    out.pitchDelta += kOrbitStep;
                } else if (sym == kX11KeyDown || sym == kX11KeyS || sym == kX11KeySUpper) {
                    out.pitchDelta -= kOrbitStep;
                } else if (sym == kX11KeyPlus || sym == kX11KeyEqual ||
                           sym == kX11KeyKpAdd || sym == kX11KeyPageUp ||
                           sym == kX11KeyZ || sym == kX11KeyZUpper) {
                    out.zoomSteps += 1.0L;
                } else if (sym == kX11KeyMinus || sym == kX11KeyKpSubtract ||
                           sym == kX11KeyPageDown) {
                    out.zoomSteps -= 1.0L;
                } else if (sym == kX11KeyR || sym == kX11KeyRUpper) {
                    out.resetCamera = true;
                } else if (sym == kX11KeyT || sym == kX11KeyTUpper) {
                    out.toggleAdaptive = true;
                } else if (sym == kX11KeyF || sym == kX11KeyFUpper) {
                    out.toggleWireframe = true;
                } else if (sym == kX11KeyG || sym == kX11KeyGUpper) {
                    out.toggleAutoZoom = true;
                } else if (sym == kX11KeySpace) {
                    out.toggleAutoRotate = true;
                }
                break;
            }
            case XCB_BUTTON_PRESS: {
                const auto* bp = reinterpret_cast<const xcb_button_press_event_t*>(event);
                if (bp->detail == 1) {
                    rotating_ = true;
                    lastMouseX_ = bp->event_x;
                    lastMouseY_ = bp->event_y;
                } else if (bp->detail == 2 || bp->detail == 3) {
                    panning_ = true;
                    lastMouseX_ = bp->event_x;
                    lastMouseY_ = bp->event_y;
                } else if (bp->detail == 4) {
                    out.zoomSteps += 1.0L;
                    out.zoomCursorX = bp->event_x;
                    out.zoomCursorY = bp->event_y;
                } else if (bp->detail == 5) {
                    out.zoomSteps -= 1.0L;
                    out.zoomCursorX = bp->event_x;
                    out.zoomCursorY = bp->event_y;
                }
                break;
            }
            case XCB_BUTTON_RELEASE: {
                const auto* br = reinterpret_cast<const xcb_button_release_event_t*>(event);
                if (br->detail == 1) {
                    rotating_ = false;
                } else if (br->detail == 2 || br->detail == 3) {
                    panning_ = false;
                }
                break;
            }
            case XCB_MOTION_NOTIFY: {
                const auto* mn = reinterpret_cast<const xcb_motion_notify_event_t*>(event);
                const int dx = mn->event_x - lastMouseX_;
                const int dy = mn->event_y - lastMouseY_;
                lastMouseX_ = mn->event_x;
                lastMouseY_ = mn->event_y;
                if (rotating_) {
                    constexpr long double kMouseSensitivity = 0.008L;
                    out.yawDelta += static_cast<long double>(dx) * kMouseSensitivity;
                    out.pitchDelta += static_cast<long double>(dy) * kMouseSensitivity;
                } else if (panning_) {
                    out.panDeltaPxX += dx;
                    out.panDeltaPxY += dy;
                }
                break;
            }
            case XCB_CONFIGURE_NOTIFY: {
                const auto* cn = reinterpret_cast<const xcb_configure_notify_event_t*>(event);
                const uint32_t newWidth = cn->width;
                const uint32_t newHeight = cn->height;
                if (newWidth != width || newHeight != height) {
                    width = newWidth;
                    height = newHeight;
                    framebufferResized = true;
                }
                break;
            }
            default:
                break;
        }
    }
};

std::vector<char> readBinaryFile(const std::string& path) {
    std::ifstream file(path, std::ios::ate | std::ios::binary);
    if (!file.is_open()) {
        throw std::runtime_error("Failed to open SPIR-V shader file: " + path);
    }

    const std::streamsize fileSize = file.tellg();
    if (fileSize <= 0 || (fileSize % 4) != 0) {
        throw std::runtime_error("Invalid SPIR-V shader size in: " + path);
    }

    std::vector<char> buffer(static_cast<std::size_t>(fileSize));
    file.seekg(0);
    file.read(buffer.data(), fileSize);
    return buffer;
}

std::vector<char> loadShaderSpirv(const char* localName, const char* fallbackPath) {
    std::ifstream localCheck(localName, std::ios::binary);
    if (localCheck.is_open()) {
        localCheck.close();
        return readBinaryFile(localName);
    }
    if (fallbackPath && fallbackPath[0] != '\0') {
        return readBinaryFile(fallbackPath);
    }
    throw std::runtime_error(std::string("Could not locate SPIR-V shader: ") + localName);
}

bool hasExtension(const std::vector<vk::ExtensionProperties>& available, const char* name) {
    for (const auto& ext : available) {
        if (std::strcmp(ext.extensionName, name) == 0) {
            return true;
        }
    }
    return false;
}

bool hasLayer(const std::vector<vk::LayerProperties>& available, const char* name) {
    for (const auto& layer : available) {
        if (std::strcmp(layer.layerName, name) == 0) {
            return true;
        }
    }
    return false;
}

class HelloNurbsApp {
public:
    HelloNurbsApp(
        bool enableValidation,
        uint64_t maxFrames,
        bool wireframe,
        bool adaptive,
        bool autoZoom,
        long double initialZoomExp,
        bool printStats
    )
        : enableValidation_(enableValidation),
          maxFrames_(maxFrames),
          wireframe_(wireframe),
          adaptive_(adaptive),
          autoZoom_(autoZoom),
          printStats_(printStats),
          camera_{kDefaultYaw, kDefaultPitch, std::clamp(initialZoomExp, kMinZoomExponent, kMaxZoomExponent), {}},
          letterCurves_(buildLetterSplineCurves()),
          vertexALayout_(evaluateNurbsCurve2D(
              0.5L,
              letterCurves_.back().degree,
              letterCurves_.back().knots,
              letterCurves_.back().controlPoints
          )),
          window_(
              kInitialWidth,
              kInitialHeight,
              wireframe ? "Vulkan Hello NURBS (Wireframe)" : "Vulkan Hello NURBS"
          ) {}

    ~HelloNurbsApp() {
        cleanup();
    }

    HelloNurbsApp(const HelloNurbsApp&) = delete;
    HelloNurbsApp& operator=(const HelloNurbsApp&) = delete;

    void run() {
        initVulkan();
        mainLoop();
    }

private:
    bool enableValidation_ = false;
    uint64_t maxFrames_ = 0;
    bool wireframe_ = false;
    bool supportsWireframe_ = false;
    bool autoRotate_ = false;
    bool adaptive_ = true;
    bool autoZoom_ = false;
    bool printStats_ = false;
    CameraState camera_{};
    std::vector<NurbsCurve2D> letterCurves_;
    std::array<long double, 2> vertexALayout_{};
    uint32_t lastTitleTriCount_ = UINT32_MAX;
    uint32_t lastTitleSegmentCount_ = UINT32_MAX;
    bool lastTitleAdaptive_ = true;
    bool lastTitleWireframe_ = false;
    long double lastTitleZoomExp_ = -9999.0L;
    std::string lastTitleRelation_;
    XcbWindow window_;

    vk::Instance instance_;
    vk::SurfaceKHR surface_;
    vk::PhysicalDevice physicalDevice_;
    vk::Device device_;
    vk::Queue graphicsQueue_;
    vk::Queue presentQueue_;

    vk::SwapchainKHR swapchain_;
    std::vector<vk::Image> swapchainImages_;
    vk::Format swapchainImageFormat_ = vk::Format::eUndefined;
    vk::Extent2D swapchainExtent_{};
    std::vector<vk::ImageView> swapchainImageViews_;

    std::vector<vk::Framebuffer> swapchainFramebuffers_;

    vk::RenderPass renderPass_;
    vk::PipelineLayout pipelineLayout_;
    vk::Pipeline triangleFillPipeline_;
    vk::Pipeline triangleWirePipeline_;
    vk::Pipeline letterPipeline_;

    std::array<vk::Buffer, kMaxFramesInFlight> vertexBuffers_{};
    std::array<vk::DeviceMemory, kMaxFramesInFlight> vertexMemories_{};
    std::array<void*, kMaxFramesInFlight> mappedVertices_{};

    vk::CommandPool commandPool_;
    std::vector<vk::CommandBuffer> commandBuffers_;

    std::vector<vk::Semaphore> imageAvailableSemaphores_;
    std::vector<vk::Semaphore> renderFinishedSemaphores_;
    std::vector<vk::Fence> inFlightFences_;
    std::vector<vk::Fence> imagesInFlight_;
    std::size_t currentFrame_ = 0;

    void initVulkan() {
        createInstance();
        createSurface();
        pickPhysicalDevice();
        createLogicalDevice();
        createSwapchain();
        createImageViews();
        createRenderPass();
        createGraphicsPipelines();
        createFramebuffers();
        createVertexBuffer();
        createCommandPool();
        createCommandBuffers();
        createSyncObjects();
    }

    // Signed distance from vertex A of V to the triangle plane in unscaled view space.
    // > 0 means A is on the camera side (in front of the triangle); < 0 means behind.
    long double computeVertexASignedDistanceToTriangle(const CameraBasis& cam) const {
        const Vec3LD t0 = layoutToUnscaledCamera(
            kTriangleLayout[0][0], kTriangleLayout[0][1], kTriangleLayout[0][2], cam
        );
        const Vec3LD t1 = layoutToUnscaledCamera(
            kTriangleLayout[1][0], kTriangleLayout[1][1], kTriangleLayout[1][2], cam
        );
        const Vec3LD t2 = layoutToUnscaledCamera(
            kTriangleLayout[2][0], kTriangleLayout[2][1], kTriangleLayout[2][2], cam
        );
        const Vec3LD av = layoutToUnscaledCamera(
            vertexALayout_[0], vertexALayout_[1], kLetterZ, cam
        );

        Vec3LD normal = normalizeLD(crossLD(t1 - t0, t2 - t0));
        if (dotLD(normal, Vec3LD{-t0.x, -t0.y, -t0.z}) < 0.0L) {
            normal = {-normal.x, -normal.y, -normal.z};
        }
        return dotLD(normal, av - t0);
    }

    static const char* vertexARelationString(long double signedDist) {
        constexpr long double kPlaneEps = 1e-5L;
        if (signedDist > kPlaneEps) {
            return "NA FRENTE do triangulo";
        }
        if (signedDist < -kPlaneEps) {
            return "ATRAS do triangulo";
        }
        return "NO PLANO do triangulo";
    }

    void printVertexAStatus(long double signedDist) const {
        const char* relation = vertexARelationString(signedDist);
        std::cout << std::fixed << std::setprecision(3)
                  << "A esta " << relation
                  << " (dist=" << static_cast<double>(signedDist)
                  << ", yaw=" << std::setprecision(2) << static_cast<double>(camera_.yaw * 180.0L / kPiLD) << " deg"
                  << ", pitch=" << static_cast<double>(camera_.pitch * 180.0L / kPiLD) << " deg"
                  << ", zoom=";
        const long double zoom = camera_.zoomScale();
        if (zoom >= 0.01L && zoom < 10000.0L) {
            std::cout << std::fixed << std::setprecision(2) << static_cast<double>(zoom) << "x)\n";
        } else {
            std::cout << std::scientific << std::setprecision(2) << static_cast<double>(zoom) << "x)\n";
        }
    }

    void mainLoop() {
        uint64_t renderedFrames = 0;
        auto lastTime = std::chrono::steady_clock::now();
        auto lastAutoPrint = lastTime;

        std::cout << "Sem Z-buffer. Vertice escolhido A (de V) = ("
                  << std::fixed << std::setprecision(3)
                  << static_cast<double>(vertexALayout_[0]) << ", "
                  << static_cast<double>(vertexALayout_[1]) << ", "
                  << static_cast<double>(kLetterZ) << ")\n";
        {
            const uint32_t w = (swapchainExtent_.width > 0) ? swapchainExtent_.width : window_.width;
            const uint32_t h = (swapchainExtent_.height > 0) ? swapchainExtent_.height : window_.height;
            const CameraBasis initCam = buildCameraBasis(camera_, w, h);
            printVertexAStatus(computeVertexASignedDistanceToTriangle(initCam));
        }

        while (!window_.shouldClose) {
            const auto now = std::chrono::steady_clock::now();
            const float dt = std::chrono::duration<float>(now - lastTime).count();
            lastTime = now;

            const WindowEvents events = window_.pollEvents();
            if (events.quit || window_.shouldClose) {
                break;
            }
            const bool manualViewChanged = applyEvents(events);

            bool autoChanged = false;
            if (autoRotate_) {
                camera_.yaw += 0.55L * static_cast<long double>(std::min(dt, 0.1f));
                autoChanged = true;
            }
            if (autoZoom_) {
                autoChanged = true;
            }

            const uint32_t w = (swapchainExtent_.width > 0) ? swapchainExtent_.width : window_.width;
            const uint32_t h = (swapchainExtent_.height > 0) ? swapchainExtent_.height : window_.height;
            const CameraBasis cam = buildCameraBasis(camera_, w, h);
            const long double signedDist = computeVertexASignedDistanceToTriangle(cam);

            if (manualViewChanged) {
                printVertexAStatus(signedDist);
            } else if (autoChanged &&
                       std::chrono::duration<float>(now - lastAutoPrint).count() >= 0.20f) {
                printVertexAStatus(signedDist);
                lastAutoPrint = now;
            }

            drawFrame();
            ++renderedFrames;
            if (maxFrames_ > 0 && renderedFrames >= maxFrames_) {
                break;
            }
        }
        if (device_) {
            device_.waitIdle();
        }
    }

    bool applyEvents(const WindowEvents& events) {
        bool viewChanged = false;
        if (events.toggleAutoRotate) {
            autoRotate_ = !autoRotate_;
        }
        if (events.toggleAutoZoom) {
            autoZoom_ = !autoZoom_;
        }
        if (events.toggleAdaptive) {
            adaptive_ = !adaptive_;
        }
        if (events.toggleWireframe && supportsWireframe_) {
            wireframe_ = !wireframe_;
        }
        if (events.resetCamera) {
            camera_ = CameraState{};
            autoRotate_ = false;
            autoZoom_ = false;
            viewChanged = true;
        }
        if (events.yawDelta != 0.0L || events.pitchDelta != 0.0L) {
            camera_.yaw += events.yawDelta;
            camera_.pitch = std::clamp(camera_.pitch + events.pitchDelta, -1.50L, 1.50L);
            viewChanged = true;
        }

        const uint32_t w = (swapchainExtent_.width > 0) ? swapchainExtent_.width : window_.width;
        const uint32_t h = (swapchainExtent_.height > 0) ? swapchainExtent_.height : window_.height;
        const CameraBasis cam = buildCameraBasis(camera_, w, h);

        if (events.panDeltaPxX != 0 || events.panDeltaPxY != 0) {
            const long double ndcDx =
                2.0L * static_cast<long double>(events.panDeltaPxX) / static_cast<long double>(cam.viewportWidth);
            const long double ndcDy =
                2.0L * static_cast<long double>(events.panDeltaPxY) / static_cast<long double>(cam.viewportHeight);
            const long double worldDx = ndcDx * kDefaultDistanceLD * cam.aspect / (cam.xyScale * cam.focalLen);
            const long double worldDy = ndcDy * kDefaultDistanceLD / (cam.xyScale * cam.focalLen);
            camera_.focus = camera_.focus - cam.right * worldDx + cam.up * worldDy;
            viewChanged = true;
        }

        long double zoomDeltaSteps = events.zoomSteps;
        if (autoZoom_) {
            zoomDeltaSteps += 0.12L;
        }
        if (zoomDeltaSteps != 0.0L) {
            long double cursorNdcX = 0.0L;
            long double cursorNdcY = 0.0L;
            if (events.zoomCursorX >= 0 && events.zoomCursorY >= 0 && w > 0 && h > 0) {
                cursorNdcX =
                    2.0L * static_cast<long double>(events.zoomCursorX) / static_cast<long double>(w) - 1.0L;
                cursorNdcY =
                    2.0L * static_cast<long double>(events.zoomCursorY) / static_cast<long double>(h) - 1.0L;
            }
            const long double oldScale = camera_.zoomScale();
            camera_.zoomExponent = std::clamp(
                camera_.zoomExponent + zoomDeltaSteps * kZoomStepExponent,
                kMinZoomExponent,
                kMaxZoomExponent
            );
            const long double newScale = camera_.zoomScale();
            const long double invDiff = (1.0L / oldScale) - (1.0L / newScale);
            const long double deltaVx =
                cursorNdcX * kDefaultDistanceLD * cam.aspect / cam.focalLen * invDiff;
            const long double deltaVy =
                -cursorNdcY * kDefaultDistanceLD / cam.focalLen * invDiff;
            camera_.focus = camera_.focus + cam.right * deltaVx + cam.up * deltaVy;
            if (events.zoomSteps != 0.0L) {
                viewChanged = true;
            }
        }
        return viewChanged;
    }

    void cleanupSwapchain() {
        if (!device_) {
            return;
        }
        for (vk::Framebuffer framebuffer : swapchainFramebuffers_) {
            device_.destroyFramebuffer(framebuffer);
        }
        swapchainFramebuffers_.clear();

        for (vk::ImageView view : swapchainImageViews_) {
            device_.destroyImageView(view);
        }
        swapchainImageViews_.clear();

        if (swapchain_) {
            device_.destroySwapchainKHR(swapchain_);
            swapchain_ = nullptr;
        }
        swapchainImages_.clear();
    }

    void cleanup() {
        if (device_) {
            device_.waitIdle();
            cleanupSwapchain();

            for (vk::Semaphore sem : renderFinishedSemaphores_) {
                device_.destroySemaphore(sem);
            }
            renderFinishedSemaphores_.clear();

            for (vk::Semaphore sem : imageAvailableSemaphores_) {
                device_.destroySemaphore(sem);
            }
            imageAvailableSemaphores_.clear();

            for (vk::Fence fence : inFlightFences_) {
                device_.destroyFence(fence);
            }
            inFlightFences_.clear();
            imagesInFlight_.clear();

            for (std::size_t i = 0; i < kMaxFramesInFlight; ++i) {
                if (mappedVertices_[i] && vertexMemories_[i]) {
                    device_.unmapMemory(vertexMemories_[i]);
                    mappedVertices_[i] = nullptr;
                }
                if (vertexBuffers_[i]) {
                    device_.destroyBuffer(vertexBuffers_[i]);
                    vertexBuffers_[i] = nullptr;
                }
                if (vertexMemories_[i]) {
                    device_.freeMemory(vertexMemories_[i]);
                    vertexMemories_[i] = nullptr;
                }
            }

            if (commandPool_) {
                device_.destroyCommandPool(commandPool_);
                commandPool_ = nullptr;
            }
            if (letterPipeline_) {
                device_.destroyPipeline(letterPipeline_);
                letterPipeline_ = nullptr;
            }
            if (triangleWirePipeline_) {
                device_.destroyPipeline(triangleWirePipeline_);
                triangleWirePipeline_ = nullptr;
            }
            if (triangleFillPipeline_) {
                device_.destroyPipeline(triangleFillPipeline_);
                triangleFillPipeline_ = nullptr;
            }
            if (pipelineLayout_) {
                device_.destroyPipelineLayout(pipelineLayout_);
                pipelineLayout_ = nullptr;
            }
            if (renderPass_) {
                device_.destroyRenderPass(renderPass_);
                renderPass_ = nullptr;
            }

            device_.destroy();
            device_ = nullptr;
        }

        if (instance_) {
            if (surface_) {
                instance_.destroySurfaceKHR(surface_);
                surface_ = nullptr;
            }
            instance_.destroy();
            instance_ = nullptr;
        }
    }

    void createInstance() {
        vk::ApplicationInfo appInfo("HelloNurbs", 1, "CG-IPRJ", 1, VK_API_VERSION_1_0);

        const std::vector<vk::ExtensionProperties> availableExts =
            vk::enumerateInstanceExtensionProperties();

        std::vector<const char*> extensions = {
            VK_KHR_SURFACE_EXTENSION_NAME,
            VK_KHR_XCB_SURFACE_EXTENSION_NAME
        };
        for (const char* required : extensions) {
            if (!hasExtension(availableExts, required)) {
                throw std::runtime_error(
                    std::string("Required Vulkan instance extension missing: ") + required
                );
            }
        }

        vk::InstanceCreateFlags flags;
        if (hasExtension(availableExts, VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME)) {
            extensions.push_back(VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME);
            flags |= vk::InstanceCreateFlagBits::eEnumeratePortabilityKHR;
        }

        std::vector<const char*> layers;
        if (enableValidation_) {
            constexpr const char* kValidationLayer = "VK_LAYER_KHRONOS_validation";
            const std::vector<vk::LayerProperties> availableLayers =
                vk::enumerateInstanceLayerProperties();
            if (hasLayer(availableLayers, kValidationLayer)) {
                layers.push_back(kValidationLayer);
            } else {
                std::cerr << "Warning: " << kValidationLayer << " not available.\n";
            }
        }

        vk::InstanceCreateInfo createInfo(
            flags,
            &appInfo,
            static_cast<uint32_t>(layers.size()),
            layers.empty() ? nullptr : layers.data(),
            static_cast<uint32_t>(extensions.size()),
            extensions.data()
        );
        instance_ = vk::createInstance(createInfo);
    }

    void createSurface() {
        vk::XcbSurfaceCreateInfoKHR surfaceInfo({}, window_.connection, window_.window);
        surface_ = instance_.createXcbSurfaceKHR(surfaceInfo);
    }

    QueueFamilyIndices findQueueFamilies(vk::PhysicalDevice device) const {
        QueueFamilyIndices indices;
        const std::vector<vk::QueueFamilyProperties> families = device.getQueueFamilyProperties();

        for (uint32_t i = 0; i < static_cast<uint32_t>(families.size()); ++i) {
            if (families[i].queueFlags & vk::QueueFlagBits::eGraphics) {
                indices.graphicsFamily = i;
            }
            if (device.getSurfaceSupportKHR(i, surface_)) {
                indices.presentFamily = i;
            }
            if (indices.isComplete()) {
                break;
            }
        }
        return indices;
    }

    SwapchainSupportDetails querySwapchainSupport(vk::PhysicalDevice device) const {
        SwapchainSupportDetails details;
        details.capabilities = device.getSurfaceCapabilitiesKHR(surface_);
        details.formats = device.getSurfaceFormatsKHR(surface_);
        details.presentModes = device.getSurfacePresentModesKHR(surface_);
        return details;
    }

    bool isDeviceSuitable(vk::PhysicalDevice device) const {
        const QueueFamilyIndices indices = findQueueFamilies(device);
        if (!indices.isComplete()) {
            return false;
        }

        const std::vector<vk::ExtensionProperties> extensions =
            device.enumerateDeviceExtensionProperties();
        if (!hasExtension(extensions, VK_KHR_SWAPCHAIN_EXTENSION_NAME)) {
            return false;
        }

        if (wireframe_ && !device.getFeatures().fillModeNonSolid) {
            return false;
        }

        const SwapchainSupportDetails swapchainSupport = querySwapchainSupport(device);
        return !swapchainSupport.formats.empty() && !swapchainSupport.presentModes.empty();
    }

    static int scoreDeviceType(vk::PhysicalDeviceType type) {
        switch (type) {
            case vk::PhysicalDeviceType::eDiscreteGpu: return 4;
            case vk::PhysicalDeviceType::eIntegratedGpu: return 3;
            case vk::PhysicalDeviceType::eVirtualGpu: return 2;
            case vk::PhysicalDeviceType::eCpu: return 1;
            default: return 0;
        }
    }

    void pickPhysicalDevice() {
        const std::vector<vk::PhysicalDevice> devices = instance_.enumeratePhysicalDevices();
        if (devices.empty()) {
            throw std::runtime_error("No Vulkan physical devices found");
        }

        int bestScore = -1;
        for (const vk::PhysicalDevice& dev : devices) {
            if (!isDeviceSuitable(dev)) {
                continue;
            }
            const int score = scoreDeviceType(dev.getProperties().deviceType);
            if (score > bestScore) {
                bestScore = score;
                physicalDevice_ = dev;
            }
        }

        if (!physicalDevice_) {
            throw std::runtime_error("Failed to find a suitable Vulkan GPU for rendering");
        }

        std::cout << "Vulkan GPU: " << physicalDevice_.getProperties().deviceName << "\n";
    }

    void createLogicalDevice() {
        const QueueFamilyIndices indices = findQueueFamilies(physicalDevice_);
        const std::unordered_set<uint32_t> uniqueFamilies = {
            indices.graphicsFamily.value(),
            indices.presentFamily.value()
        };

        const float queuePriority = 1.0f;
        std::vector<vk::DeviceQueueCreateInfo> queueCreateInfos;
        queueCreateInfos.reserve(uniqueFamilies.size());
        for (uint32_t family : uniqueFamilies) {
            queueCreateInfos.emplace_back(vk::DeviceQueueCreateFlags{}, family, 1, &queuePriority);
        }

        const std::vector<vk::ExtensionProperties> availableExts =
            physicalDevice_.enumerateDeviceExtensionProperties();
        std::vector<const char*> deviceExtensions = {VK_KHR_SWAPCHAIN_EXTENSION_NAME};
        if (hasExtension(availableExts, "VK_KHR_portability_subset")) {
            deviceExtensions.push_back("VK_KHR_portability_subset");
        }

        const vk::PhysicalDeviceFeatures supportedFeatures = physicalDevice_.getFeatures();
        supportsWireframe_ = (supportedFeatures.fillModeNonSolid == VK_TRUE);

        vk::PhysicalDeviceFeatures deviceFeatures{};
        if (supportsWireframe_) {
            deviceFeatures.fillModeNonSolid = VK_TRUE;
        }
        vk::DeviceCreateInfo createInfo(
            {},
            static_cast<uint32_t>(queueCreateInfos.size()),
            queueCreateInfos.data(),
            0, nullptr,
            static_cast<uint32_t>(deviceExtensions.size()),
            deviceExtensions.data(),
            &deviceFeatures
        );

        device_ = physicalDevice_.createDevice(createInfo);
        graphicsQueue_ = device_.getQueue(indices.graphicsFamily.value(), 0);
        presentQueue_ = device_.getQueue(indices.presentFamily.value(), 0);
    }

    uint32_t findMemoryType(uint32_t typeFilter, vk::MemoryPropertyFlags properties) const {
        const vk::PhysicalDeviceMemoryProperties memProps = physicalDevice_.getMemoryProperties();
        for (uint32_t i = 0; i < memProps.memoryTypeCount; ++i) {
            const bool typeSupported = (typeFilter & (1u << i)) != 0;
            const bool flagsMatch = (memProps.memoryTypes[i].propertyFlags & properties) == properties;
            if (typeSupported && flagsMatch) {
                return i;
            }
        }
        throw std::runtime_error("Failed to find suitable Vulkan memory type");
    }

    static vk::SurfaceFormatKHR chooseSurfaceFormat(
        const std::vector<vk::SurfaceFormatKHR>& formats
    ) {
        for (const auto& format : formats) {
            if (format.format == vk::Format::eB8G8R8A8Srgb &&
                format.colorSpace == vk::ColorSpaceKHR::eSrgbNonlinear) {
                return format;
            }
        }
        return formats.front();
    }

    static vk::PresentModeKHR choosePresentMode(
        const std::vector<vk::PresentModeKHR>& presentModes
    ) {
        for (const auto& mode : presentModes) {
            if (mode == vk::PresentModeKHR::eMailbox) {
                return mode;
            }
        }
        return vk::PresentModeKHR::eFifo;
    }

    vk::Extent2D chooseSwapExtent(const vk::SurfaceCapabilitiesKHR& capabilities) const {
        if (capabilities.currentExtent.width != std::numeric_limits<uint32_t>::max()) {
            return capabilities.currentExtent;
        }
        vk::Extent2D extent{window_.width, window_.height};
        extent.width = std::clamp(
            extent.width, capabilities.minImageExtent.width, capabilities.maxImageExtent.width
        );
        extent.height = std::clamp(
            extent.height, capabilities.minImageExtent.height, capabilities.maxImageExtent.height
        );
        return extent;
    }

    void createSwapchain() {
        const SwapchainSupportDetails support = querySwapchainSupport(physicalDevice_);
        const vk::SurfaceFormatKHR surfaceFormat = chooseSurfaceFormat(support.formats);
        const vk::PresentModeKHR presentMode = choosePresentMode(support.presentModes);
        const vk::Extent2D extent = chooseSwapExtent(support.capabilities);

        uint32_t imageCount = support.capabilities.minImageCount + 1;
        if (support.capabilities.maxImageCount > 0 &&
            imageCount > support.capabilities.maxImageCount) {
            imageCount = support.capabilities.maxImageCount;
        }

        const QueueFamilyIndices indices = findQueueFamilies(physicalDevice_);
        const std::array<uint32_t, 2> queueFamilyIndices = {
            indices.graphicsFamily.value(),
            indices.presentFamily.value()
        };

        vk::SharingMode sharingMode = vk::SharingMode::eExclusive;
        uint32_t queueIndexCount = 0;
        const uint32_t* queueIndexPtr = nullptr;
        if (indices.graphicsFamily != indices.presentFamily) {
            sharingMode = vk::SharingMode::eConcurrent;
            queueIndexCount = static_cast<uint32_t>(queueFamilyIndices.size());
            queueIndexPtr = queueFamilyIndices.data();
        }

        vk::SwapchainCreateInfoKHR createInfo(
            {},
            surface_,
            imageCount,
            surfaceFormat.format,
            surfaceFormat.colorSpace,
            extent,
            1,
            vk::ImageUsageFlagBits::eColorAttachment,
            sharingMode,
            queueIndexCount,
            queueIndexPtr,
            support.capabilities.currentTransform,
            vk::CompositeAlphaFlagBitsKHR::eOpaque,
            presentMode,
            VK_TRUE
        );

        swapchain_ = device_.createSwapchainKHR(createInfo);
        swapchainImages_ = device_.getSwapchainImagesKHR(swapchain_);
        swapchainImageFormat_ = surfaceFormat.format;
        swapchainExtent_ = extent;
    }

    void createImageViews() {
        swapchainImageViews_.reserve(swapchainImages_.size());
        for (vk::Image image : swapchainImages_) {
            vk::ImageViewCreateInfo viewInfo(
                {},
                image,
                vk::ImageViewType::e2D,
                swapchainImageFormat_,
                vk::ComponentMapping{},
                vk::ImageSubresourceRange(vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1)
            );
            swapchainImageViews_.push_back(device_.createImageView(viewInfo));
        }
    }

    void createRenderPass() {
        vk::AttachmentDescription colorAttachment(
            {},
            swapchainImageFormat_,
            vk::SampleCountFlagBits::e1,
            vk::AttachmentLoadOp::eClear,
            vk::AttachmentStoreOp::eStore,
            vk::AttachmentLoadOp::eDontCare,
            vk::AttachmentStoreOp::eDontCare,
            vk::ImageLayout::eUndefined,
            vk::ImageLayout::ePresentSrcKHR
        );

        vk::AttachmentReference colorAttachmentRef(0, vk::ImageLayout::eColorAttachmentOptimal);

        vk::SubpassDescription subpass(
            {},
            vk::PipelineBindPoint::eGraphics,
            0, nullptr,
            1, &colorAttachmentRef
        );

        vk::SubpassDependency dependency(
            VK_SUBPASS_EXTERNAL,
            0,
            vk::PipelineStageFlagBits::eColorAttachmentOutput,
            vk::PipelineStageFlagBits::eColorAttachmentOutput,
            {},
            vk::AccessFlagBits::eColorAttachmentWrite
        );

        vk::RenderPassCreateInfo renderPassInfo(
            {},
            1, &colorAttachment,
            1, &subpass,
            1, &dependency
        );
        renderPass_ = device_.createRenderPass(renderPassInfo);
    }

    vk::ShaderModule createShaderModule(const std::vector<char>& code) const {
        vk::ShaderModuleCreateInfo createInfo(
            {},
            code.size(),
            reinterpret_cast<const uint32_t*>(code.data())
        );
        return device_.createShaderModule(createInfo);
    }

    vk::Pipeline buildGraphicsPipeline(
        const std::array<vk::PipelineShaderStageCreateInfo, 2>& shaderStages,
        vk::PrimitiveTopology topology,
        vk::PolygonMode polygonMode,
        vk::CullModeFlags cullMode,
        bool enableBlend
    ) const {
        const vk::VertexInputBindingDescription bindingDesc = Vertex::getBindingDescription();
        const std::array<vk::VertexInputAttributeDescription, 2> attrDescs =
            Vertex::getAttributeDescriptions();

        vk::PipelineVertexInputStateCreateInfo vertexInputInfo(
            {},
            1, &bindingDesc,
            static_cast<uint32_t>(attrDescs.size()), attrDescs.data()
        );
        vk::PipelineInputAssemblyStateCreateInfo inputAssembly(
            {}, topology, VK_FALSE
        );

        vk::PipelineViewportStateCreateInfo viewportState({}, 1, nullptr, 1, nullptr);

        vk::PipelineRasterizationStateCreateInfo rasterizer(
            {},
            VK_FALSE,
            VK_FALSE,
            polygonMode,
            cullMode,
            vk::FrontFace::eClockwise,
            VK_FALSE,
            0.0f, 0.0f, 0.0f,
            1.0f
        );

        vk::PipelineMultisampleStateCreateInfo multisampling(
            {}, vk::SampleCountFlagBits::e1, VK_FALSE
        );

        vk::PipelineColorBlendAttachmentState colorBlendAttachment(
            enableBlend ? VK_TRUE : VK_FALSE,
            enableBlend ? vk::BlendFactor::eSrcAlpha : vk::BlendFactor::eOne,
            enableBlend ? vk::BlendFactor::eOneMinusSrcAlpha : vk::BlendFactor::eZero,
            vk::BlendOp::eAdd,
            vk::BlendFactor::eOne,
            vk::BlendFactor::eZero,
            vk::BlendOp::eAdd,
            vk::ColorComponentFlagBits::eR |
            vk::ColorComponentFlagBits::eG |
            vk::ColorComponentFlagBits::eB |
            vk::ColorComponentFlagBits::eA
        );

        vk::PipelineColorBlendStateCreateInfo colorBlending(
            {}, VK_FALSE, vk::LogicOp::eCopy, 1, &colorBlendAttachment
        );

        const std::array<vk::DynamicState, 2> dynamicStates = {
            vk::DynamicState::eViewport,
            vk::DynamicState::eScissor
        };
        vk::PipelineDynamicStateCreateInfo dynamicState(
            {}, static_cast<uint32_t>(dynamicStates.size()), dynamicStates.data()
        );

        vk::GraphicsPipelineCreateInfo pipelineInfo(
            {},
            static_cast<uint32_t>(shaderStages.size()),
            shaderStages.data(),
            &vertexInputInfo,
            &inputAssembly,
            nullptr,
            &viewportState,
            &rasterizer,
            &multisampling,
            nullptr, // No depth/stencil state (Z-buffer disabled)
            &colorBlending,
            &dynamicState,
            pipelineLayout_,
            renderPass_,
            0
        );

        auto result = device_.createGraphicsPipeline({}, pipelineInfo);
        if (result.result != vk::Result::eSuccess) {
            throw std::runtime_error("Failed to create Vulkan graphics pipeline");
        }
        return result.value;
    }

    void createGraphicsPipelines() {
#ifdef HELLO_NURBS_VERT_SPV_PATH
        const char* vertFallback = HELLO_NURBS_VERT_SPV_PATH;
#else
        const char* vertFallback = nullptr;
#endif
#ifdef HELLO_NURBS_FRAG_SPV_PATH
        const char* fragFallback = HELLO_NURBS_FRAG_SPV_PATH;
#else
        const char* fragFallback = nullptr;
#endif

        const std::vector<char> vertCode =
            loadShaderSpirv("hello-nurbs.vert.spv", vertFallback);
        const std::vector<char> fragCode =
            loadShaderSpirv("hello-nurbs.frag.spv", fragFallback);

        vk::ShaderModule vertModule = createShaderModule(vertCode);
        vk::ShaderModule fragModule = createShaderModule(fragCode);

        try {
            const std::array<vk::PipelineShaderStageCreateInfo, 2> shaderStages = {{
                {{}, vk::ShaderStageFlagBits::eVertex, vertModule, "main"},
                {{}, vk::ShaderStageFlagBits::eFragment, fragModule, "main"}
            }};

            vk::PushConstantRange pushConstantRange(
                vk::ShaderStageFlagBits::eVertex,
                0,
                sizeof(PushConstants)
            );
            vk::PipelineLayoutCreateInfo layoutInfo({}, 0, nullptr, 1, &pushConstantRange);
            pipelineLayout_ = device_.createPipelineLayout(layoutInfo);

            triangleFillPipeline_ = buildGraphicsPipeline(
                shaderStages,
                vk::PrimitiveTopology::eTriangleList,
                vk::PolygonMode::eFill,
                vk::CullModeFlagBits::eNone,
                true
            );
            if (supportsWireframe_) {
                triangleWirePipeline_ = buildGraphicsPipeline(
                    shaderStages,
                    vk::PrimitiveTopology::eTriangleList,
                    vk::PolygonMode::eLine,
                    vk::CullModeFlagBits::eNone,
                    true
                );
            }
            letterPipeline_ = buildGraphicsPipeline(
                shaderStages,
                vk::PrimitiveTopology::eLineList,
                vk::PolygonMode::eFill,
                vk::CullModeFlagBits::eNone,
                false
            );

            device_.destroyShaderModule(fragModule);
            device_.destroyShaderModule(vertModule);
        } catch (...) {
            device_.destroyShaderModule(fragModule);
            device_.destroyShaderModule(vertModule);
            throw;
        }
    }

    void createFramebuffers() {
        swapchainFramebuffers_.reserve(swapchainImageViews_.size());
        for (vk::ImageView view : swapchainImageViews_) {
            vk::FramebufferCreateInfo framebufferInfo(
                {},
                renderPass_,
                1,
                &view,
                swapchainExtent_.width,
                swapchainExtent_.height,
                1
            );
            swapchainFramebuffers_.push_back(device_.createFramebuffer(framebufferInfo));
        }
    }

    void createVertexBuffer() {
        const vk::DeviceSize bufferSize = sizeof(Vertex) * kMaxSceneVertices;

        for (std::size_t i = 0; i < kMaxFramesInFlight; ++i) {
            vk::BufferCreateInfo bufferInfo(
                {},
                bufferSize,
                vk::BufferUsageFlagBits::eVertexBuffer,
                vk::SharingMode::eExclusive
            );
            vertexBuffers_[i] = device_.createBuffer(bufferInfo);

            const vk::MemoryRequirements memReqs =
                device_.getBufferMemoryRequirements(vertexBuffers_[i]);
            const uint32_t memTypeIndex = findMemoryType(
                memReqs.memoryTypeBits,
                vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent
            );
            vertexMemories_[i] =
                device_.allocateMemory(vk::MemoryAllocateInfo(memReqs.size, memTypeIndex));
            device_.bindBufferMemory(vertexBuffers_[i], vertexMemories_[i], 0);
            mappedVertices_[i] = device_.mapMemory(vertexMemories_[i], 0, bufferSize);
        }
    }

    void createCommandPool() {
        const QueueFamilyIndices indices = findQueueFamilies(physicalDevice_);
        vk::CommandPoolCreateInfo poolInfo(
            vk::CommandPoolCreateFlagBits::eResetCommandBuffer,
            indices.graphicsFamily.value()
        );
        commandPool_ = device_.createCommandPool(poolInfo);
    }

    void createCommandBuffers() {
        vk::CommandBufferAllocateInfo allocInfo(
            commandPool_,
            vk::CommandBufferLevel::ePrimary,
            static_cast<uint32_t>(kMaxFramesInFlight)
        );
        commandBuffers_ = device_.allocateCommandBuffers(allocInfo);
    }

    void createSyncObjects() {
        imageAvailableSemaphores_.reserve(kMaxFramesInFlight);
        inFlightFences_.reserve(kMaxFramesInFlight);
        for (std::size_t i = 0; i < kMaxFramesInFlight; ++i) {
            imageAvailableSemaphores_.push_back(device_.createSemaphore(vk::SemaphoreCreateInfo{}));
            inFlightFences_.push_back(
                device_.createFence(vk::FenceCreateInfo(vk::FenceCreateFlagBits::eSignaled))
            );
        }
        createPerImageSyncObjects();
    }

    void createPerImageSyncObjects() {
        for (vk::Semaphore sem : renderFinishedSemaphores_) {
            device_.destroySemaphore(sem);
        }
        renderFinishedSemaphores_.clear();
        renderFinishedSemaphores_.reserve(swapchainImages_.size());
        for (std::size_t i = 0; i < swapchainImages_.size(); ++i) {
            renderFinishedSemaphores_.push_back(device_.createSemaphore(vk::SemaphoreCreateInfo{}));
        }
        imagesInFlight_.assign(swapchainImages_.size(), vk::Fence{});
    }

    void recreateSwapchain() {
        while ((window_.width == 0 || window_.height == 0) && !window_.shouldClose) {
            const WindowEvents events = window_.waitEvents();
            applyEvents(events);
        }
        if (window_.shouldClose) {
            return;
        }

        device_.waitIdle();
        cleanupSwapchain();
        createSwapchain();
        createImageViews();
        createFramebuffers();
        createPerImageSyncObjects();
    }

    void recordCommandBuffer(
        vk::CommandBuffer cmd,
        uint32_t imageIndex,
        std::size_t frameIndex,
        uint32_t triangleVertexCount,
        uint32_t letterVertexCount,
        bool vertexAInFront
    ) const {
        cmd.begin(vk::CommandBufferBeginInfo{});

        const vk::ClearValue clearColor =
            vk::ClearColorValue(std::array<float, 4>{0.08f, 0.09f, 0.12f, 1.0f});
        vk::RenderPassBeginInfo renderPassInfo(
            renderPass_,
            swapchainFramebuffers_[imageIndex],
            vk::Rect2D({0, 0}, swapchainExtent_),
            1,
            &clearColor
        );

        cmd.beginRenderPass(renderPassInfo, vk::SubpassContents::eInline);

        vk::Viewport viewport(
            0.0f, 0.0f,
            static_cast<float>(swapchainExtent_.width),
            static_cast<float>(swapchainExtent_.height),
            0.0f, 1.0f
        );
        cmd.setViewport(0, 1, &viewport);

        vk::Rect2D scissor({0, 0}, swapchainExtent_);
        cmd.setScissor(0, 1, &scissor);

        const PushConstants pc{makeIdentityMat4().m};
        cmd.pushConstants(
            pipelineLayout_,
            vk::ShaderStageFlagBits::eVertex,
            0,
            static_cast<uint32_t>(sizeof(PushConstants)),
            &pc
        );

        const vk::DeviceSize offset = 0;
        cmd.bindVertexBuffers(0, 1, &vertexBuffers_[frameIndex], &offset);

        // Painter's algorithm without Z-buffer: draw the farther layer first, closer layer second.
        auto drawLettersAndMarker = [&]() {
            if (letterVertexCount > 0) {
                cmd.bindPipeline(vk::PipelineBindPoint::eGraphics, letterPipeline_);
                cmd.draw(letterVertexCount, 1, triangleVertexCount, 0);
            }
        };
        auto drawTriangle = [&]() {
            if (triangleVertexCount > 0) {
                const vk::Pipeline triPipeline =
                    (wireframe_ && triangleWirePipeline_) ? triangleWirePipeline_ : triangleFillPipeline_;
                cmd.bindPipeline(vk::PipelineBindPoint::eGraphics, triPipeline);
                cmd.draw(triangleVertexCount, 1, 0, 0);
            }
        };

        if (vertexAInFront) {
            drawTriangle();
            drawLettersAndMarker();
        } else {
            drawLettersAndMarker();
            drawTriangle();
        }

        cmd.endRenderPass();
        cmd.end();
    }

    void updateWindowTitle(uint32_t triCount, uint32_t segCount, const char* relation) {
        if (triCount == lastTitleTriCount_ &&
            segCount == lastTitleSegmentCount_ &&
            adaptive_ == lastTitleAdaptive_ &&
            wireframe_ == lastTitleWireframe_ &&
            lastTitleRelation_ == relation &&
            std::abs(camera_.zoomExponent - lastTitleZoomExp_) < 1e-4L) {
            return;
        }
        lastTitleTriCount_ = triCount;
        lastTitleSegmentCount_ = segCount;
        lastTitleAdaptive_ = adaptive_;
        lastTitleWireframe_ = wireframe_;
        lastTitleZoomExp_ = camera_.zoomExponent;
        lastTitleRelation_ = relation;

        std::ostringstream oss;
        oss << "Vulkan Hello NURBS (Sem Z-Buffer) | A " << relation
            << (wireframe_ ? " | Wireframe" : "")
            << (adaptive_ ? " | Adaptive: " : " | Uniform: ")
            << triCount << " tris, " << segCount << " segs | Zoom: ";
        const long double zoom = camera_.zoomScale();
        if (zoom >= 0.01L && zoom < 10000.0L) {
            oss << std::fixed << std::setprecision(2) << static_cast<double>(zoom) << "x";
        } else {
            oss << std::scientific << std::setprecision(2) << zoom << "x";
        }
        window_.setTitle(oss.str());
    }

    void drawFrame() {
        const vk::Result waitResult =
            device_.waitForFences(1, &inFlightFences_[currentFrame_], VK_TRUE, UINT64_MAX);
        if (waitResult != vk::Result::eSuccess) {
            throw std::runtime_error("waitForFences failed");
        }

        uint32_t imageIndex = 0;
        const vk::Result acquireResult = device_.acquireNextImageKHR(
            swapchain_,
            UINT64_MAX,
            imageAvailableSemaphores_[currentFrame_],
            {},
            &imageIndex
        );
        if (acquireResult == vk::Result::eErrorOutOfDateKHR) {
            recreateSwapchain();
            return;
        }
        if (acquireResult != vk::Result::eSuccess && acquireResult != vk::Result::eSuboptimalKHR) {
            throw std::runtime_error("Failed to acquire swapchain image");
        }

        if (imagesInFlight_[imageIndex]) {
            const vk::Result imgWait =
                device_.waitForFences(1, &imagesInFlight_[imageIndex], VK_TRUE, UINT64_MAX);
            if (imgWait != vk::Result::eSuccess) {
                throw std::runtime_error("waitForFences (image in flight) failed");
            }
        }
        imagesInFlight_[imageIndex] = inFlightFences_[currentFrame_];

        const vk::Result resetResult = device_.resetFences(1, &inFlightFences_[currentFrame_]);
        if (resetResult != vk::Result::eSuccess) {
            throw std::runtime_error("resetFences failed");
        }

        const CameraBasis cam =
            buildCameraBasis(camera_, swapchainExtent_.width, swapchainExtent_.height);
        const SceneData scene =
            buildSceneVertices(letterCurves_, vertexALayout_, adaptive_, cam);
        const std::size_t copyCount = std::min<std::size_t>(scene.vertices.size(), kMaxSceneVertices);
        if (copyCount > 0) {
            std::memcpy(mappedVertices_[currentFrame_], scene.vertices.data(), sizeof(Vertex) * copyCount);
        }
        const uint32_t safeTriVerts = static_cast<uint32_t>(
            std::min<std::size_t>(scene.triangleVertexCount, copyCount)
        );
        const uint32_t safeLetterVerts = static_cast<uint32_t>(
            std::min<std::size_t>(scene.letterVertexCount, copyCount - safeTriVerts)
        );
        const long double signedDist = computeVertexASignedDistanceToTriangle(cam);
        const char* relation = vertexARelationString(signedDist);
        updateWindowTitle(safeTriVerts / 3, safeLetterVerts / 2, relation);
        if (printStats_) {
            std::cout << (adaptive_ ? "[Adaptive]" : "[Uniform]")
                      << " tris=" << (safeTriVerts / 3)
                      << " segs=" << (safeLetterVerts / 2)
                      << " A=" << relation
                      << " zoom=" << static_cast<double>(camera_.zoomScale()) << "x\n";
        }

        vk::CommandBuffer cmd = commandBuffers_[currentFrame_];
        cmd.reset();
        recordCommandBuffer(
            cmd, imageIndex, currentFrame_, safeTriVerts, safeLetterVerts, signedDist > 0.0L
        );

        const vk::PipelineStageFlags waitStage = vk::PipelineStageFlagBits::eColorAttachmentOutput;
        vk::SubmitInfo submitInfo(
            1, &imageAvailableSemaphores_[currentFrame_],
            &waitStage,
            1, &cmd,
            1, &renderFinishedSemaphores_[imageIndex]
        );
        if (graphicsQueue_.submit(1, &submitInfo, inFlightFences_[currentFrame_]) !=
            vk::Result::eSuccess) {
            throw std::runtime_error("Failed to submit draw command buffer");
        }

        vk::PresentInfoKHR presentInfo(
            1, &renderFinishedSemaphores_[imageIndex],
            1, &swapchain_,
            &imageIndex
        );
        const vk::Result presentResult = presentQueue_.presentKHR(&presentInfo);
        if (presentResult == vk::Result::eErrorOutOfDateKHR ||
            presentResult == vk::Result::eSuboptimalKHR ||
            window_.framebufferResized) {
            window_.framebufferResized = false;
            recreateSwapchain();
        } else if (presentResult != vk::Result::eSuccess) {
            throw std::runtime_error("Failed to present swapchain image");
        }

        currentFrame_ = (currentFrame_ + 1) % kMaxFramesInFlight;
    }
};

} // namespace

int main(int argc, char** argv) {
    bool enableValidation =
#ifdef NDEBUG
        false;
#else
        true;
#endif
    uint64_t maxFrames = 0;
    bool wireframe = false;
    bool adaptive = true;
    bool autoZoom = false;
    bool printStats = false;
    long double initialZoomExp = 0.0L;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--validate") {
            enableValidation = true;
        } else if (arg == "--no-validate") {
            enableValidation = false;
        } else if (arg == "--wireframe") {
            wireframe = true;
        } else if (arg == "--fill") {
            wireframe = false;
        } else if (arg == "--adaptive") {
            adaptive = true;
        } else if (arg == "--uniform") {
            adaptive = false;
        } else if (arg == "--auto-zoom") {
            autoZoom = true;
        } else if (arg == "--stats") {
            printStats = true;
        } else if (arg == "--zoom-exp" && i + 1 < argc) {
            initialZoomExp = std::strtold(argv[++i], nullptr);
        } else if (arg == "--frames" && i + 1 < argc) {
            maxFrames = std::strtoull(argv[++i], nullptr, 10);
        } else if (arg == "--help" || arg == "-h") {
            std::cout << "Usage: " << argv[0]
                      << " [--frames N] [--wireframe | --fill] [--adaptive | --uniform]"
                      << " [--auto-zoom] [--zoom-exp E] [--stats] [--validate | --no-validate]\n"
                      << "Controls:\n"
                      << "  Left drag / Arrows / WASD        : Rotate 3D\n"
                      << "  Right/Middle drag                : Pan\n"
                      << "  Scroll / + - / PgUp PgDn / Z     : Infinite zoom (toward cursor on wheel)\n"
                      << "  T                                : Toggle adaptive vs uniform tessellation\n"
                      << "  F                                : Toggle fill vs wireframe triangle\n"
                      << "  G                                : Toggle continuous auto-zoom in\n"
                      << "  Space                            : Toggle auto-rotation\n"
                      << "  R                                : Reset camera\n"
                      << "  Esc                              : Quit\n";
            return 0;
        } else {
            std::cerr << "Unknown argument: " << arg << "\n";
            return 1;
        }
    }

    try {
        HelloNurbsApp app(
            enableValidation, maxFrames, wireframe, adaptive, autoZoom, initialZoomExp, printStats
        );
        app.run();
        return 0;
    } catch (const vk::SystemError& err) {
        std::cerr << "Vulkan Error: " << err.what() << "\n";
        return 1;
    } catch (const std::exception& err) {
        std::cerr << "Error: " << err.what() << "\n";
        return 1;
    }
}
