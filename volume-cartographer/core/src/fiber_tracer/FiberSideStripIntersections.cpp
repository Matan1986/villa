#include "vc/fiber_tracer/FiberSideStripIntersections.hpp"

#include <vc_object_store/geometry/Geometry.hpp>

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iterator>
#include <limits>
#include <mutex>
#include <optional>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace vc::fiber_tracer {
namespace {

constexpr double kEpsilon = 1.0e-12;
constexpr int kMicroDim = 8;
constexpr int kMacroMicroDim = 8;
constexpr int kSuperMacroDim = 8;

double dot(const cv::Vec3d& a, const cv::Vec3d& b)
{
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

double norm(const cv::Vec3d& v)
{
    return std::sqrt(std::max(0.0, dot(v, v)));
}

cv::Vec3d normalizedOrZero(const cv::Vec3d& v)
{
    const double n = norm(v);
    if (n <= kEpsilon ||
        !std::isfinite(v[0]) || !std::isfinite(v[1]) || !std::isfinite(v[2])) {
        return {0.0, 0.0, 0.0};
    }
    return v * (1.0 / n);
}

bool finitePoint(const cv::Vec3d& p)
{
    return std::isfinite(p[0]) && std::isfinite(p[1]) && std::isfinite(p[2]);
}

std::vector<double> cumulativeArclengths(const FiberPolyline& fiber)
{
    std::vector<double> lengths(fiber.points.size(), 0.0);
    for (size_t i = 1; i < fiber.points.size(); ++i) {
        const double step = norm(fiber.points[i] - fiber.points[i - 1]);
        lengths[i] = lengths[i - 1] + (std::isfinite(step) ? step : 0.0);
    }
    return lengths;
}

double squaredDistance(const cv::Vec3d& a, const cv::Vec3d& b)
{
    const cv::Vec3d delta = a - b;
    return dot(delta, delta);
}

struct StripTriangle {
    cv::Vec3d p0{0.0, 0.0, 0.0};
    cv::Vec3d p1{0.0, 0.0, 0.0};
    cv::Vec3d p2{0.0, 0.0, 0.0};
    cv::Vec2d uv0{0.0, 0.0};
    cv::Vec2d uv1{0.0, 0.0};
    cv::Vec2d uv2{0.0, 0.0};
};

struct StripTriangleHit {
    cv::Vec3d point{0.0, 0.0, 0.0};
    cv::Vec2d uv{0.0, 0.0};
    double lineParameter = 0.0;
};

struct TaggedIntersection {
    uint64_t triKey = 0;
    FiberSideStripIntersection hit{};
};

struct BlockBounds {
    float min[3]{0.0f, 0.0f, 0.0f};
    float max[3]{0.0f, 0.0f, 0.0f};
    float maxTriEdge = 0.0f;
    float nRef[3]{0.0f, 0.0f, 0.0f};
    float coneRadius = std::numeric_limits<float>::infinity();
    float minNormalLen = 0.0f;
};

struct MicroBlock {
    BlockBounds bounds{};
    int r0 = 0;
    int c0 = 0;
    uint64_t tri0Mask = 0;
    uint64_t tri1Mask = 0;
};

struct MacroBlock {
    BlockBounds bounds{};
    size_t firstMicro = 0;
    uint32_t microCount = 0;
};

struct SuperBlock {
    BlockBounds bounds{};
    size_t firstMacro = 0;
    uint32_t macroCount = 0;
};

struct StripGridIndex {
    int quadRows = 0;
    int quadCols = 0;
    size_t totalTriangles = 0;
    BlockBounds rootBounds{};
    std::vector<MicroBlock> microBlocks;
    std::vector<MacroBlock> macroBlocks;
    std::vector<SuperBlock> superBlocks;
};

cv::Vec3d toVec3d(const cv::Vec3f& point)
{
    return {static_cast<double>(point[0]),
            static_cast<double>(point[1]),
            static_cast<double>(point[2])};
}

cv::Vec3d componentMin(const cv::Vec3d& a, const cv::Vec3d& b)
{
    return {std::min(a[0], b[0]), std::min(a[1], b[1]), std::min(a[2], b[2])};
}

cv::Vec3d componentMax(const cv::Vec3d& a, const cv::Vec3d& b)
{
    return {std::max(a[0], b[0]), std::max(a[1], b[1]), std::max(a[2], b[2])};
}

size_t sideStripWorkerCount(size_t requestedWorkers, size_t workItems)
{
    if (workItems == 0) {
        return 1;
    }
    const unsigned hw = std::thread::hardware_concurrency();
    const size_t defaultWorkers =
        std::max<size_t>(1, static_cast<size_t>(hw > 1 ? (hw + 1) / 2 : 1));
    const size_t requested =
        requestedWorkers > 0 ? requestedWorkers : defaultWorkers;
    return std::max<size_t>(1, std::min(requested, workItems));
}

uint64_t makeTriangleOrderKey(int row, int col, int quadCols, uint64_t triIdx)
{
    return ((static_cast<uint64_t>(row) * static_cast<uint64_t>(quadCols) +
             static_cast<uint64_t>(col))
            << 1U) |
           triIdx;
}

bool acceptStripTriangle(const cv::Vec3d& p0,
                         const cv::Vec3d& p1,
                         const cv::Vec3d& p2,
                         cv::Vec3d& outNormal,
                         double& outNormalLen)
{
    if (!finitePoint(p0) || !finitePoint(p1) || !finitePoint(p2)) {
        return false;
    }
    outNormal = (p1 - p0).cross(p2 - p0);
    outNormalLen = norm(outNormal);
    if (outNormalLen <= kEpsilon) {
        return false;
    }
    return true;
}

struct MicroBoundsAccumulator {
    float bMin[3]{std::numeric_limits<float>::infinity(),
                  std::numeric_limits<float>::infinity(),
                  std::numeric_limits<float>::infinity()};
    float bMax[3]{-std::numeric_limits<float>::infinity(),
                  -std::numeric_limits<float>::infinity(),
                  -std::numeric_limits<float>::infinity()};
    double maxEdgeSq = 0.0;
    float nRefF[3]{0.0f, 0.0f, 0.0f};
    cv::Vec3d nRefD{0.0, 0.0, 0.0};
    double maxConeDistSq = 0.0;
    double minNormLenD = std::numeric_limits<double>::infinity();
    bool hasNormalRef = false;
    bool allNormalsFinite = true;

    void addAcceptedTriangle(const cv::Vec3f& v0f,
                             const cv::Vec3f& v1f,
                             const cv::Vec3f& v2f,
                             const cv::Vec3d& v0,
                             const cv::Vec3d& v1,
                             const cv::Vec3d& v2,
                             const cv::Vec3d& normal,
                             double normalLen,
                             bool needNormalCone)
    {
        for (int k = 0; k < 3; ++k) {
            bMin[k] = std::min(bMin[k], std::min(std::min(v0f[k], v1f[k]), v2f[k]));
            bMax[k] = std::max(bMax[k], std::max(std::max(v0f[k], v1f[k]), v2f[k]));
        }

        const cv::Vec3d e01 = v1 - v0;
        const cv::Vec3d e02 = v2 - v0;
        const cv::Vec3d e12 = v2 - v1;
        const double triEdgeSq =
            std::max(dot(e01, e01), std::max(dot(e02, e02), dot(e12, e12)));
        if (!std::isfinite(triEdgeSq)) {
            maxEdgeSq = std::numeric_limits<double>::infinity();
        } else {
            maxEdgeSq = std::max(maxEdgeSq, triEdgeSq);
        }

        if (!needNormalCone) {
            allNormalsFinite = false;
            return;
        }
        if (!finitePoint(normal) || !std::isfinite(normalLen)) {
            allNormalsFinite = false;
            return;
        }
        minNormLenD = std::min(minNormLenD, normalLen);
        const cv::Vec3d nHat = normal * (1.0 / normalLen);
        if (!finitePoint(nHat)) {
            allNormalsFinite = false;
            return;
        }
        if (!hasNormalRef) {
            nRefF[0] = static_cast<float>(nHat[0]);
            nRefF[1] = static_cast<float>(nHat[1]);
            nRefF[2] = static_cast<float>(nHat[2]);
            nRefD = {static_cast<double>(nRefF[0]),
                     static_cast<double>(nRefF[1]),
                     static_cast<double>(nRefF[2])};
            const cv::Vec3d diff = nHat - nRefD;
            maxConeDistSq = dot(diff, diff);
            hasNormalRef = true;
        } else {
            const cv::Vec3d oriented = (dot(nHat, nRefD) >= 0.0) ? nHat : -nHat;
            const cv::Vec3d diff = oriented - nRefD;
            maxConeDistSq = std::max(maxConeDistSq, dot(diff, diff));
        }
    }

    BlockBounds finalize() const
    {
        BlockBounds out;
        for (int k = 0; k < 3; ++k) {
            out.min[k] = bMin[k];
            out.max[k] = bMax[k];
        }
        if (!std::isfinite(maxEdgeSq)) {
            out.maxTriEdge = std::numeric_limits<float>::infinity();
        } else if (maxEdgeSq <= 0.0) {
            out.maxTriEdge = 0.0f;
        } else {
            out.maxTriEdge = std::nextafter(static_cast<float>(std::sqrt(maxEdgeSq)),
                                            std::numeric_limits<float>::infinity());
        }

        if (!allNormalsFinite || !hasNormalRef ||
            !std::isfinite(maxConeDistSq) || !std::isfinite(minNormLenD)) {
            out.nRef[0] = 0.0f;
            out.nRef[1] = 0.0f;
            out.nRef[2] = 0.0f;
            out.coneRadius = std::numeric_limits<float>::infinity();
            out.minNormalLen = 0.0f;
        } else {
            const double maxConeDist = std::sqrt(std::max(0.0, maxConeDistSq));
            out.nRef[0] = nRefF[0];
            out.nRef[1] = nRefF[1];
            out.nRef[2] = nRefF[2];
            out.coneRadius = std::nextafter(static_cast<float>(maxConeDist + 1.0e-7),
                                            std::numeric_limits<float>::infinity());
            out.minNormalLen = std::max(
                0.0f,
                std::nextafter(static_cast<float>(minNormLenD * (1.0 - 1.0e-7)),
                               -std::numeric_limits<float>::infinity()));
        }
        return out;
    }
};

template <typename BlockT>
BlockBounds mergeChildBounds(const BlockT* children, size_t count, bool needNormalCones)
{
    BlockBounds merged;
    if (count == 0) {
        return merged;
    }
    const BlockBounds& firstB = children[0].bounds;
    for (int k = 0; k < 3; ++k) {
        merged.min[k] = firstB.min[k];
        merged.max[k] = firstB.max[k];
        merged.nRef[k] = firstB.nRef[k];
    }
    merged.maxTriEdge = firstB.maxTriEdge;

    const cv::Vec3d refD{static_cast<double>(firstB.nRef[0]),
                         static_cast<double>(firstB.nRef[1]),
                         static_cast<double>(firstB.nRef[2])};
    bool normalsValid = needNormalCones;
    double maxConeDist = 0.0;
    float minNormLen = std::numeric_limits<float>::infinity();

    for (size_t i = 0; i < count; ++i) {
        const BlockBounds& cb = children[i].bounds;
        for (int k = 0; k < 3; ++k) {
            merged.min[k] = std::min(merged.min[k], cb.min[k]);
            merged.max[k] = std::max(merged.max[k], cb.max[k]);
        }
        if (!std::isfinite(cb.maxTriEdge) || !std::isfinite(merged.maxTriEdge)) {
            merged.maxTriEdge = std::numeric_limits<float>::infinity();
        } else {
            merged.maxTriEdge = std::max(merged.maxTriEdge, cb.maxTriEdge);
        }

        if (normalsValid) {
            if (!std::isfinite(cb.coneRadius) || cb.minNormalLen <= 0.0f) {
                normalsValid = false;
            } else {
                minNormLen = std::min(minNormLen, cb.minNormalLen);
                const cv::Vec3d childRefD{static_cast<double>(cb.nRef[0]),
                                          static_cast<double>(cb.nRef[1]),
                                          static_cast<double>(cb.nRef[2])};
                const cv::Vec3d orientedChild =
                    (dot(childRefD, refD) >= 0.0) ? childRefD : -childRefD;
                const double mergedDist =
                    static_cast<double>(cb.coneRadius) + norm(orientedChild - refD);
                maxConeDist = std::max(maxConeDist, mergedDist);
            }
        }
    }

    if (!normalsValid || !std::isfinite(maxConeDist) || !std::isfinite(minNormLen)) {
        merged.nRef[0] = 0.0f;
        merged.nRef[1] = 0.0f;
        merged.nRef[2] = 0.0f;
        merged.coneRadius = std::numeric_limits<float>::infinity();
        merged.minNormalLen = 0.0f;
    } else {
        merged.coneRadius = std::nextafter(static_cast<float>(maxConeDist + 1.0e-7),
                                           std::numeric_limits<float>::infinity());
        merged.minNormalLen = minNormLen;
    }
    return merged;
}

StripGridIndex buildStripGridIndex(const cv::Mat_<cv::Vec3f>& points, bool needNormalCones)
{
    StripGridIndex index;
    if (points.rows < 2 || points.cols < 2) {
        return index;
    }
    index.quadRows = points.rows - 1;
    index.quadCols = points.cols - 1;

    const int microRows = (index.quadRows + kMicroDim - 1) / kMicroDim;
    const int microCols = (index.quadCols + kMicroDim - 1) / kMicroDim;
    const int macroRows = (microRows + kMacroMicroDim - 1) / kMacroMicroDim;
    const int macroCols = (microCols + kMacroMicroDim - 1) / kMacroMicroDim;
    const int superRows = (macroRows + kSuperMacroDim - 1) / kSuperMacroDim;
    const int superCols = (macroCols + kSuperMacroDim - 1) / kSuperMacroDim;

    index.microBlocks.reserve(static_cast<size_t>(microRows) *
                              static_cast<size_t>(microCols));
    index.macroBlocks.reserve(static_cast<size_t>(macroRows) *
                              static_cast<size_t>(macroCols));
    index.superBlocks.reserve(static_cast<size_t>(superRows) *
                              static_cast<size_t>(superCols));

    for (int superRow = 0; superRow < superRows; ++superRow) {
        const int macroRBegin = superRow * kSuperMacroDim;
        const int macroREnd = std::min(macroRows, macroRBegin + kSuperMacroDim);
        for (int superCol = 0; superCol < superCols; ++superCol) {
            const int macroCBegin = superCol * kSuperMacroDim;
            const int macroCEnd = std::min(macroCols, macroCBegin + kSuperMacroDim);
            const size_t firstMacro = index.macroBlocks.size();

            for (int macroRow = macroRBegin; macroRow < macroREnd; ++macroRow) {
                const int mrBegin = macroRow * kMacroMicroDim;
                const int mrEnd = std::min(microRows, mrBegin + kMacroMicroDim);
                for (int macroCol = macroCBegin; macroCol < macroCEnd; ++macroCol) {
                    const int mcBegin = macroCol * kMacroMicroDim;
                    const int mcEnd = std::min(microCols, mcBegin + kMacroMicroDim);
                    const size_t firstMicro = index.microBlocks.size();

                    for (int mr = mrBegin; mr < mrEnd; ++mr) {
                        const int r0 = mr * kMicroDim;
                        const int rEnd = std::min(index.quadRows, r0 + kMicroDim);
                        for (int mc = mcBegin; mc < mcEnd; ++mc) {
                            const int c0 = mc * kMicroDim;
                            const int cEnd = std::min(index.quadCols, c0 + kMicroDim);

                            uint64_t tri0Mask = 0;
                            uint64_t tri1Mask = 0;
                            MicroBoundsAccumulator acc;

                            for (int row = r0; row < rEnd; ++row) {
                                const int dr = row - r0;
                                for (int col = c0; col < cEnd; ++col) {
                                    const cv::Vec3f p00f = points(row, col);
                                    const cv::Vec3f p01f = points(row, col + 1);
                                    const cv::Vec3f p10f = points(row + 1, col);
                                    const cv::Vec3f p11f = points(row + 1, col + 1);
                                    if (!vc::geometry::validSurfacePoint(p00f) ||
                                        !vc::geometry::validSurfacePoint(p01f) ||
                                        !vc::geometry::validSurfacePoint(p10f) ||
                                        !vc::geometry::validSurfacePoint(p11f)) {
                                        continue;
                                    }

                                    const unsigned bit =
                                        static_cast<unsigned>(dr * kMicroDim + (col - c0));
                                    const cv::Vec3d p00 = toVec3d(p00f);
                                    const cv::Vec3d p01 = toVec3d(p01f);
                                    const cv::Vec3d p10 = toVec3d(p10f);
                                    const cv::Vec3d p11 = toVec3d(p11f);

                                    cv::Vec3d normal;
                                    double normalLen = 0.0;
                                    if (acceptStripTriangle(p00, p10, p11, normal, normalLen)) {
                                        tri0Mask |= (uint64_t{1} << bit);
                                        ++index.totalTriangles;
                                        acc.addAcceptedTriangle(p00f,
                                                                p10f,
                                                                p11f,
                                                                p00,
                                                                p10,
                                                                p11,
                                                                normal,
                                                                normalLen,
                                                                needNormalCones);
                                    }
                                    if (acceptStripTriangle(p00, p11, p01, normal, normalLen)) {
                                        tri1Mask |= (uint64_t{1} << bit);
                                        ++index.totalTriangles;
                                        acc.addAcceptedTriangle(p00f,
                                                                p11f,
                                                                p01f,
                                                                p00,
                                                                p11,
                                                                p01,
                                                                normal,
                                                                normalLen,
                                                                needNormalCones);
                                    }
                                }
                            }

                            if ((tri0Mask | tri1Mask) != 0) {
                                MicroBlock mb;
                                mb.bounds = acc.finalize();
                                mb.r0 = r0;
                                mb.c0 = c0;
                                mb.tri0Mask = tri0Mask;
                                mb.tri1Mask = tri1Mask;
                                index.microBlocks.push_back(mb);
                            }
                        }
                    }

                    const size_t microCount = index.microBlocks.size() - firstMicro;
                    if (microCount > 0) {
                        MacroBlock macro;
                        macro.firstMicro = firstMicro;
                        macro.microCount = static_cast<uint32_t>(microCount);
                        macro.bounds = mergeChildBounds(
                            index.microBlocks.data() + firstMicro, microCount, needNormalCones);
                        index.macroBlocks.push_back(macro);
                    }
                }
            }

            const size_t macroCount = index.macroBlocks.size() - firstMacro;
            if (macroCount > 0) {
                SuperBlock sb;
                sb.firstMacro = firstMacro;
                sb.macroCount = static_cast<uint32_t>(macroCount);
                sb.bounds = mergeChildBounds(
                    index.macroBlocks.data() + firstMacro, macroCount, needNormalCones);
                index.superBlocks.push_back(sb);
            }
        }
    }

    if (!index.superBlocks.empty()) {
        index.rootBounds = mergeChildBounds(
            index.superBlocks.data(), index.superBlocks.size(), needNormalCones);
    }
    return index;
}

bool segmentBoxIntersectsBlock(const cv::Vec3d& segBoxMin,
                               const cv::Vec3d& segBoxMax,
                               const BlockBounds& b,
                               double pad)
{
    return segBoxMin[0] <= static_cast<double>(b.max[0]) + pad &&
           static_cast<double>(b.min[0]) - pad <= segBoxMax[0] &&
           segBoxMin[1] <= static_cast<double>(b.max[1]) + pad &&
           static_cast<double>(b.min[1]) - pad <= segBoxMax[1] &&
           segBoxMin[2] <= static_cast<double>(b.max[2]) + pad &&
           static_cast<double>(b.min[2]) - pad <= segBoxMax[2];
}

bool segmentBoxIntersectsTriangle(const cv::Vec3d& segBoxMin,
                                  const cv::Vec3d& segBoxMax,
                                  const cv::Vec3d& p0,
                                  const cv::Vec3d& p1,
                                  const cv::Vec3d& p2,
                                  double pad)
{
    const cv::Vec3d triMin = componentMin(componentMin(p0, p1), p2);
    const cv::Vec3d triMax = componentMax(componentMax(p0, p1), p2);
    return segBoxMin[0] <= triMax[0] + pad && triMin[0] - pad <= segBoxMax[0] &&
           segBoxMin[1] <= triMax[1] + pad && triMin[1] - pad <= segBoxMax[1] &&
           segBoxMin[2] <= triMax[2] + pad && triMin[2] - pad <= segBoxMax[2];
}

bool branchLinkIntersectsBlock(const cv::Vec3d& origin,
                               const cv::Vec3d& direction,
                               const BlockBounds& b)
{
    if (!(b.maxTriEdge < 375.0f)) {
        return true;
    }

    constexpr double kMachEps = std::numeric_limits<double>::epsilon();
    const double eMax = static_cast<double>(b.maxTriEdge);
    const double detErr = 8.0 * kMachEps * (eMax * eMax);
    double detLower = 0.0;
    if (std::isfinite(b.coneRadius) && b.minNormalLen > 0.0f) {
        const double cosRef =
            std::abs(direction[0] * static_cast<double>(b.nRef[0]) +
                     direction[1] * static_cast<double>(b.nRef[1]) +
                     direction[2] * static_cast<double>(b.nRef[2])) -
            1.0e-7;
        const double coneGap = cosRef - static_cast<double>(b.coneRadius);
        if (coneGap > 0.0) {
            detLower = static_cast<double>(b.minNormalLen) * coneGap - detErr;
        }
    }

    const double detFloor = kEpsilon - detErr;
    const double detBound = std::max(detLower, detFloor);
    if (!(detBound > 0.5e-12)) {
        return true;
    }

    const double bMid0 = 0.5 * (static_cast<double>(b.min[0]) + static_cast<double>(b.max[0]));
    const double bMid1 = 0.5 * (static_cast<double>(b.min[1]) + static_cast<double>(b.max[1]));
    const double bMid2 = 0.5 * (static_cast<double>(b.min[2]) + static_cast<double>(b.max[2]));
    const double bHalf0 = 0.5 * (static_cast<double>(b.max[0]) - static_cast<double>(b.min[0]));
    const double bHalf1 = 0.5 * (static_cast<double>(b.max[1]) - static_cast<double>(b.min[1]));
    const double bHalf2 = 0.5 * (static_cast<double>(b.max[2]) - static_cast<double>(b.min[2]));
    const double bHalfMax = std::max(bHalf0, std::max(bHalf1, bHalf2));
    const double distMax =
        std::max(std::abs(origin[0] - bMid0),
                 std::max(std::abs(origin[1] - bMid1), std::abs(origin[2] - bMid2))) +
        bHalfMax;

    const double delta =
        1.0e-9 * (1.0 + eMax) +
        (256.0 * kMachEps / detBound) * distMax * (eMax * eMax);
    if (!std::isfinite(delta)) {
        return true;
    }

    double tEnter = -std::numeric_limits<double>::infinity();
    double tExit = std::numeric_limits<double>::infinity();
    for (int k = 0; k < 3; ++k) {
        const double lo = static_cast<double>(b.min[k]) - delta;
        const double hi = static_cast<double>(b.max[k]) + delta;
        if (!(std::abs(direction[k]) > 0.0)) {
            if (!(origin[k] >= lo && origin[k] <= hi)) {
                return false;
            }
        } else {
            const double t0 = (lo - origin[k]) / direction[k];
            const double t1 = (hi - origin[k]) / direction[k];
            const double tMin = std::min(t0, t1);
            const double tMax = std::max(t0, t1);
            if (!std::isfinite(tMin) || !std::isfinite(tMax)) {
                continue;
            }
            const double padMin = 4.0 * kMachEps * (std::abs(tMin) + 1.0);
            const double padMax = 4.0 * kMachEps * (std::abs(tMax) + 1.0);
            tEnter = std::max(tEnter, tMin - padMin);
            tExit = std::min(tExit, tMax + padMax);
            if (!(tEnter <= tExit)) {
                return false;
            }
        }
    }
    return tEnter <= tExit;
}

std::optional<StripTriangleHit> intersectLineTriangle(
    const cv::Vec3d& origin,
    const cv::Vec3d& direction,
    const StripTriangle& triangle,
    std::optional<std::pair<double, double>> lineRange)
{
    if (!finitePoint(origin) || !finitePoint(direction)) {
        return std::nullopt;
    }
    const cv::Vec3d edge1 = triangle.p1 - triangle.p0;
    const cv::Vec3d edge2 = triangle.p2 - triangle.p0;
    const cv::Vec3d h = direction.cross(edge2);
    const double det = dot(edge1, h);
    if (!std::isfinite(det) || std::abs(det) <= kEpsilon) {
        return std::nullopt;
    }

    const double invDet = 1.0 / det;
    const cv::Vec3d s = origin - triangle.p0;
    const double u = invDet * dot(s, h);
    if (!std::isfinite(u) || u < -kEpsilon || u > 1.0 + kEpsilon) {
        return std::nullopt;
    }

    const cv::Vec3d q = s.cross(edge1);
    const double v = invDet * dot(direction, q);
    if (!std::isfinite(v) || v < -kEpsilon || u + v > 1.0 + kEpsilon) {
        return std::nullopt;
    }

    const double t = invDet * dot(edge2, q);
    if (!std::isfinite(t)) {
        return std::nullopt;
    }
    if (lineRange && (t < lineRange->first - kEpsilon ||
                      t > lineRange->second + kEpsilon)) {
        return std::nullopt;
    }

    const double bary0 = std::clamp(1.0 - u - v, 0.0, 1.0);
    const double bary1 = std::clamp(u, 0.0, 1.0);
    const double bary2 = std::clamp(v, 0.0, 1.0);
    StripTriangleHit hit;
    hit.point = origin + direction * t;
    hit.uv = triangle.uv0 * bary0 + triangle.uv1 * bary1 + triangle.uv2 * bary2;
    hit.lineParameter = t;
    if (!finitePoint(hit.point) ||
        !std::isfinite(hit.uv[0]) ||
        !std::isfinite(hit.uv[1])) {
        return std::nullopt;
    }
    return hit;
}

double branchLinkProjectionScore(const FiberSideStripIntersection& intersection)
{
    if (finitePoint(intersection.projectionTarget) && finitePoint(intersection.point)) {
        return squaredDistance(intersection.projectionTarget, intersection.point);
    }
    return std::abs(intersection.distance);
}

bool sameBranchLinkProjection(const FiberSideStripIntersection& lhs,
                              const FiberSideStripIntersection& rhs)
{
    return lhs.source == FiberSideStripIntersectionSource::BranchLink &&
           rhs.source == FiberSideStripIntersectionSource::BranchLink &&
           lhs.fiberId == rhs.fiberId &&
           finitePoint(lhs.connectorStart) &&
           finitePoint(rhs.connectorStart) &&
           finitePoint(lhs.projectionTarget) &&
           finitePoint(rhs.projectionTarget) &&
           lhs.branchLinkIndex == rhs.branchLinkIndex &&
           lhs.branchLinkIndex != std::numeric_limits<size_t>::max() &&
           squaredDistance(lhs.connectorStart, rhs.connectorStart) <= 1.0e-12 &&
           squaredDistance(lhs.projectionTarget, rhs.projectionTarget) <= 1.0e-12;
}

std::vector<FiberSideStripIntersection> keepNearestBranchLinkProjections(
    std::vector<FiberSideStripIntersection> intersections,
    size_t branchLinkCount)
{
    if (intersections.empty() ||
        intersections.front().source != FiberSideStripIntersectionSource::BranchLink) {
        return intersections;
    }

    std::vector<FiberSideStripIntersection> filtered;
    filtered.reserve(intersections.size());

    constexpr size_t kNoSlot = std::numeric_limits<size_t>::max();
    const bool useDenseSlots = branchLinkCount > 0 && branchLinkCount <= intersections.size() * 8 + 256;
    std::vector<size_t> denseSlots;
    std::unordered_map<size_t, size_t> sparseSlots;
    if (useDenseSlots) {
        denseSlots.assign(branchLinkCount, kNoSlot);
    } else {
        sparseSlots.reserve(std::min(intersections.size(), branchLinkCount));
    }

    for (auto& intersection : intersections) {
        if (intersection.source != FiberSideStripIntersectionSource::BranchLink ||
            !finitePoint(intersection.connectorStart) ||
            !finitePoint(intersection.projectionTarget)) {
            filtered.push_back(std::move(intersection));
            continue;
        }

        const size_t linkIdx = intersection.branchLinkIndex;
        if (linkIdx < branchLinkCount) {
            size_t slot = kNoSlot;
            if (useDenseSlots) {
                slot = denseSlots[linkIdx];
            } else {
                const auto it = sparseSlots.find(linkIdx);
                if (it != sparseSlots.end()) {
                    slot = it->second;
                }
            }

            if (slot != kNoSlot && sameBranchLinkProjection(filtered[slot], intersection)) {
                if (branchLinkProjectionScore(intersection) <
                    branchLinkProjectionScore(filtered[slot])) {
                    filtered[slot] = std::move(intersection);
                }
                continue;
            }
            if (slot == kNoSlot) {
                const size_t newSlot = filtered.size();
                if (useDenseSlots) {
                    denseSlots[linkIdx] = newSlot;
                } else {
                    sparseSlots.emplace(linkIdx, newSlot);
                }
                filtered.push_back(std::move(intersection));
                continue;
            }
        }

        const auto existing = std::find_if(
            filtered.begin(),
            filtered.end(),
            [&intersection](const FiberSideStripIntersection& candidate) {
                return sameBranchLinkProjection(candidate, intersection);
            });
        if (existing == filtered.end()) {
            filtered.push_back(std::move(intersection));
            continue;
        }
        if (branchLinkProjectionScore(intersection) <
            branchLinkProjectionScore(*existing)) {
            *existing = std::move(intersection);
        }
    }
    return filtered;
}

struct ThreadJoinGuard {
    std::vector<std::thread>& threads;
    std::atomic<bool>& cancelled;
    std::condition_variable& cv;

    ~ThreadJoinGuard() noexcept
    {
        bool anyJoinable = false;
        for (const auto& t : threads) {
            if (t.joinable()) {
                anyJoinable = true;
                break;
            }
        }
        if (anyJoinable) {
            cancelled.store(true, std::memory_order_relaxed);
            cv.notify_all();
            for (auto& t : threads) {
                if (t.joinable()) {
                    t.join();
                }
            }
        }
    }
};

template <typename ExecuteChunkFn>
bool runChunkedPhase(size_t chunkCount,
                     size_t totalWork,
                     size_t requestedWorkers,
                     size_t progressStep,
                     FiberSideStripProgressPhase phase,
                     const FiberSideStripProgressCallback& progressCallback,
                     const FiberSideStripCancelCallback& cancelCallback,
                     ExecuteChunkFn&& executeChunk)
{
    if (chunkCount == 0 || totalWork == 0) {
        return !(cancelCallback && cancelCallback());
    }

    const size_t workerCount = sideStripWorkerCount(requestedWorkers, chunkCount);
    if (workerCount == 1) {
        std::vector<TaggedIntersection> scratch;
        scratch.reserve(16);
        std::atomic<bool> cancelled{false};
        size_t completed = 0;
        size_t lastProgress = 0;

        for (size_t chunk = 0; chunk < chunkCount; ++chunk) {
            if (cancelCallback && cancelCallback()) {
                return false;
            }
            const size_t workDone = executeChunk(chunk, cancelled, scratch);
            if (cancelled.load(std::memory_order_relaxed)) {
                return false;
            }
            completed += workDone;
            if (progressCallback &&
                completed < totalWork &&
                completed >= lastProgress + progressStep) {
                progressCallback(phase, completed, totalWork);
                lastProgress = completed;
            }
        }
        if (cancelled.load(std::memory_order_relaxed) ||
            (cancelCallback && cancelCallback())) {
            return false;
        }
        return true;
    }

    std::atomic<size_t> nextChunk{0};
    std::atomic<size_t> completedWork{0};
    std::atomic<bool> cancelled{false};
    std::mutex stateMutex;
    std::condition_variable stateCv;
    size_t activeWorkers = 0;
    size_t notifiedProgress = 0;
    std::exception_ptr firstException;

    std::vector<std::thread> workers;
    workers.reserve(workerCount);

    auto workerMain = [&]() {
        try {
            std::vector<TaggedIntersection> scratch;
            scratch.reserve(16);
            while (!cancelled.load(std::memory_order_relaxed)) {
                const size_t chunk = nextChunk.fetch_add(1, std::memory_order_relaxed);
                if (chunk >= chunkCount) {
                    break;
                }
                const size_t workDone = executeChunk(chunk, cancelled, scratch);
                if (cancelled.load(std::memory_order_relaxed)) {
                    {
                        std::lock_guard<std::mutex> lock(stateMutex);
                    }
                    stateCv.notify_one();
                    break;
                }
                const size_t newCompleted =
                    completedWork.fetch_add(workDone, std::memory_order_relaxed) + workDone;
                if (progressCallback) {
                    bool shouldNotify = false;
                    {
                        std::lock_guard<std::mutex> lock(stateMutex);
                        if (newCompleted >= totalWork ||
                            newCompleted >= notifiedProgress + progressStep) {
                            notifiedProgress = newCompleted;
                            shouldNotify = true;
                        }
                    }
                    if (shouldNotify) {
                        stateCv.notify_one();
                    }
                }
            }
        } catch (...) {
            {
                std::lock_guard<std::mutex> lock(stateMutex);
                if (!firstException) {
                    firstException = std::current_exception();
                }
                cancelled.store(true, std::memory_order_relaxed);
            }
            stateCv.notify_one();
        }
        {
            std::lock_guard<std::mutex> lock(stateMutex);
            --activeWorkers;
        }
        stateCv.notify_one();
    };

    ThreadJoinGuard joinGuard{workers, cancelled, stateCv};

    for (size_t worker = 0; worker < workerCount; ++worker) {
        {
            std::lock_guard<std::mutex> lock(stateMutex);
            ++activeWorkers;
        }
        try {
            workers.emplace_back(workerMain);
        } catch (...) {
            {
                std::lock_guard<std::mutex> lock(stateMutex);
                --activeWorkers;
            }
            cancelled.store(true, std::memory_order_relaxed);
            stateCv.notify_all();
            throw;
        }
    }

    size_t lastProgress = 0;
    while (true) {
        if (cancelCallback &&
            !cancelled.load(std::memory_order_relaxed) &&
            cancelCallback()) {
            cancelled.store(true, std::memory_order_relaxed);
            break;
        }
        const size_t completed = completedWork.load(std::memory_order_relaxed);
        if (progressCallback &&
            completed < totalWork &&
            completed >= lastProgress + progressStep &&
            !cancelled.load(std::memory_order_relaxed)) {
            progressCallback(phase, completed, totalWork);
            lastProgress = completed;
        }

        std::unique_lock<std::mutex> lock(stateMutex);
        if (activeWorkers == 0 || cancelled.load(std::memory_order_relaxed)) {
            break;
        }
        const size_t latestCompleted = completedWork.load(std::memory_order_relaxed);
        if (progressCallback &&
            latestCompleted < totalWork &&
            latestCompleted >= lastProgress + progressStep) {
            continue;
        }
        if (cancelCallback) {
            stateCv.wait_for(lock, std::chrono::milliseconds(25));
        } else {
            stateCv.wait(lock);
        }
    }

    for (auto& worker : workers) {
        if (worker.joinable()) {
            worker.join();
        }
    }
    if (firstException) {
        std::rethrow_exception(firstException);
    }
    if (cancelled.load(std::memory_order_relaxed) ||
        (cancelCallback && cancelCallback())) {
        return false;
    }
    return true;
}

void flushSortedTaggedHits(std::vector<TaggedIntersection>& tagged,
                           std::vector<FiberSideStripIntersection>& dest)
{
    if (tagged.size() >= 2) {
        std::sort(tagged.begin(),
                  tagged.end(),
                  [](const TaggedIntersection& lhs, const TaggedIntersection& rhs) {
                      return lhs.triKey < rhs.triKey;
                  });
    }
    for (auto& item : tagged) {
        dest.push_back(std::move(item.hit));
    }
    tagged.clear();
}

} // namespace

std::vector<FiberSideStripIntersection> fiberSideStripIntersections(
    const FiberSideStripQueryOptions& options,
    FiberSideStripProgressCallback progressCallback,
    FiberSideStripCancelCallback cancelCallback)
{
    if (progressCallback) {
        progressCallback(FiberSideStripProgressPhase::BuildStripTriangles, 0, 0);
    }
    const StripGridIndex gridIndex =
        buildStripGridIndex(options.stripPoints, !options.branchLinks.empty());
    if (gridIndex.totalTriangles == 0) {
        return {};
    }

    const cv::Mat_<cv::Vec3f>& points = options.stripPoints;
    const double padding =
        std::isfinite(options.aabbPadding) && options.aabbPadding >= 0.0
            ? options.aabbPadding
            : 0.0;
    const double pad = padding > 0.0 ? padding : 0.0;

    std::unordered_set<uint64_t> excluded(options.excludedFiberIds.begin(),
                                          options.excludedFiberIds.end());

    std::vector<FiberSideStripIntersection> intersections;

    struct PreparedBranchLink {
        const FiberSideStripLineQuery* link = nullptr;
        cv::Vec3d direction{0.0, 0.0, 0.0};
        bool valid = false;
    };

    std::vector<PreparedBranchLink> branchLinks;
    branchLinks.reserve(options.branchLinks.size());
    for (const auto& link : options.branchLinks) {
        PreparedBranchLink prepared;
        prepared.link = &link;
        prepared.direction = normalizedOrZero(link.direction);
        prepared.valid =
            link.fiberId != 0 &&
            finitePoint(link.point) &&
            norm(prepared.direction) > kEpsilon;
        branchLinks.push_back(prepared);
    }

    const size_t totalTriangles = gridIndex.totalTriangles;
    const size_t branchTriangleWork = branchLinks.size() * totalTriangles;
    if (progressCallback) {
        progressCallback(FiberSideStripProgressPhase::BranchLinks,
                         0,
                         branchTriangleWork);
    }
    if (branchTriangleWork > 0) {
        const size_t linksPerChunk =
            std::clamp<size_t>(branchLinks.size() / 256, 1, 16);
        const size_t chunkCount =
            (branchLinks.size() + linksPerChunk - 1) / linksPerChunk;
        std::vector<std::vector<FiberSideStripIntersection>> chunkHits(chunkCount);

        const bool branchOk = runChunkedPhase(
            chunkCount,
            branchTriangleWork,
            options.workerThreads,
            4096,
            FiberSideStripProgressPhase::BranchLinks,
            progressCallback,
            cancelCallback,
            [&](size_t chunk,
                std::atomic<bool>& cancelled,
                std::vector<TaggedIntersection>& scratch) -> size_t {
                const size_t beginLink = chunk * linksPerChunk;
                const size_t endLink = std::min(branchLinks.size(), beginLink + linksPerChunk);
                auto& out = chunkHits[chunk];

                for (size_t linkIndex = beginLink; linkIndex < endLink; ++linkIndex) {
                    if (cancelCallback && cancelCallback()) {
                        cancelled.store(true, std::memory_order_relaxed);
                        return 0;
                    }
                    const auto& link = branchLinks[linkIndex];
                    if (!link.valid || !link.link) {
                        continue;
                    }
                    scratch.clear();
                    const cv::Vec3d& origin = link.link->point;
                    const cv::Vec3d& dir = link.direction;

                    if (!branchLinkIntersectsBlock(origin, dir, gridIndex.rootBounds)) {
                        continue;
                    }
                    for (const SuperBlock& super : gridIndex.superBlocks) {
                        if (cancelCallback && cancelCallback()) {
                            cancelled.store(true, std::memory_order_relaxed);
                            return 0;
                        }
                        if (!branchLinkIntersectsBlock(origin, dir, super.bounds)) {
                            continue;
                        }
                        const size_t macroEnd = super.firstMacro + super.macroCount;
                        for (size_t macIdx = super.firstMacro; macIdx < macroEnd; ++macIdx) {
                            const MacroBlock& macro = gridIndex.macroBlocks[macIdx];
                            if (cancelCallback && cancelCallback()) {
                                cancelled.store(true, std::memory_order_relaxed);
                                return 0;
                            }
                            if (!branchLinkIntersectsBlock(origin, dir, macro.bounds)) {
                                continue;
                            }
                            const size_t microEnd = macro.firstMicro + macro.microCount;
                            for (size_t mi = macro.firstMicro; mi < microEnd; ++mi) {
                                const MicroBlock& mb = gridIndex.microBlocks[mi];
                                if (!branchLinkIntersectsBlock(origin, dir, mb.bounds)) {
                                    continue;
                                }
                                uint64_t quadMask = mb.tri0Mask | mb.tri1Mask;
                                while (quadMask != 0) {
                                    if (cancelCallback && cancelCallback()) {
                                        cancelled.store(true, std::memory_order_relaxed);
                                        return 0;
                                    }
                                    const unsigned bit =
                                        static_cast<unsigned>(std::countr_zero(quadMask));
                                    quadMask &= (quadMask - 1);

                                    const int row = mb.r0 + static_cast<int>(bit / kMicroDim);
                                    const int col = mb.c0 + static_cast<int>(bit % kMicroDim);
                                    const cv::Vec3d p00 = toVec3d(points(row, col));
                                    const cv::Vec3d p11 = toVec3d(points(row + 1, col + 1));
                                    const double r0d = static_cast<double>(row);
                                    const double r1d = static_cast<double>(row + 1);
                                    const double c0d = static_cast<double>(col);
                                    const double c1d = static_cast<double>(col + 1);

                                    if (((mb.tri0Mask >> bit) & uint64_t{1}) != 0) {
                                        const StripTriangle tri{
                                            p00,
                                            toVec3d(points(row + 1, col)),
                                            p11,
                                            {r0d, c0d},
                                            {r1d, c0d},
                                            {r1d, c1d}};
                                        const auto hit =
                                            intersectLineTriangle(origin, dir, tri, std::nullopt);
                                        if (hit) {
                                            FiberSideStripIntersection item;
                                            item.fiberId = link.link->fiberId;
                                            item.generation = uint64_t{1};
                                            item.segmentIndex = -1;
                                            item.arclength = hit->lineParameter;
                                            item.point = hit->point;
                                            item.stripRow = hit->uv[0];
                                            item.stripCol = hit->uv[1];
                                            item.distance = std::abs(hit->lineParameter);
                                            item.source =
                                                FiberSideStripIntersectionSource::BranchLink;
                                            item.connectorStart = link.link->connectorStart;
                                            item.projectionTarget = link.link->point;
                                            item.branchLinkIndex = linkIndex;
                                            scratch.push_back(TaggedIntersection{
                                                makeTriangleOrderKey(
                                                    row, col, gridIndex.quadCols, 0),
                                                item});
                                        }
                                    }
                                    if (((mb.tri1Mask >> bit) & uint64_t{1}) != 0) {
                                        const StripTriangle tri{
                                            p00,
                                            p11,
                                            toVec3d(points(row, col + 1)),
                                            {r0d, c0d},
                                            {r1d, c1d},
                                            {r0d, c1d}};
                                        const auto hit =
                                            intersectLineTriangle(origin, dir, tri, std::nullopt);
                                        if (hit) {
                                            FiberSideStripIntersection item;
                                            item.fiberId = link.link->fiberId;
                                            item.generation = uint64_t{1};
                                            item.segmentIndex = -1;
                                            item.arclength = hit->lineParameter;
                                            item.point = hit->point;
                                            item.stripRow = hit->uv[0];
                                            item.stripCol = hit->uv[1];
                                            item.distance = std::abs(hit->lineParameter);
                                            item.source =
                                                FiberSideStripIntersectionSource::BranchLink;
                                            item.connectorStart = link.link->connectorStart;
                                            item.projectionTarget = link.link->point;
                                            item.branchLinkIndex = linkIndex;
                                            scratch.push_back(TaggedIntersection{
                                                makeTriangleOrderKey(
                                                    row, col, gridIndex.quadCols, 1),
                                                item});
                                        }
                                    }
                                }
                            }
                        }
                    }
                    flushSortedTaggedHits(scratch, out);
                }
                return (endLink - beginLink) * totalTriangles;
            });

        if (!branchOk) {
            return {};
        }

        size_t totalBranchHits = 0;
        for (const auto& local : chunkHits) {
            totalBranchHits += local.size();
        }
        intersections.reserve(totalBranchHits);
        for (auto& local : chunkHits) {
            intersections.insert(intersections.end(),
                                 std::make_move_iterator(local.begin()),
                                 std::make_move_iterator(local.end()));
        }
        if (progressCallback) {
            progressCallback(FiberSideStripProgressPhase::BranchLinks,
                             branchTriangleWork,
                             branchTriangleWork);
        }
    }

    std::vector<const FiberPolyline*> fibers;
    if (!options.queryFibers.empty()) {
        fibers.reserve(options.queryFibers.size());
        for (const FiberPolyline* fiber : options.queryFibers) {
            if (fiber) {
                fibers.push_back(fiber);
            }
        }
    }

    if (!fibers.empty()) {
        if (progressCallback) {
            progressCallback(FiberSideStripProgressPhase::BuildTriangleIndex,
                             0,
                             totalTriangles);
        }
        if (cancelCallback || progressCallback) {
            for (size_t step = 0; step < totalTriangles; step += 4096) {
                if (cancelCallback && cancelCallback()) {
                    return {};
                }
                const size_t done = std::min(totalTriangles, step + 4096);
                if (progressCallback) {
                    progressCallback(FiberSideStripProgressPhase::BuildTriangleIndex,
                                     done,
                                     totalTriangles);
                }
            }
        }

        struct SegmentJob {
            const FiberPolyline* fiber = nullptr;
            size_t pointIndex = 0;
            double startArclength = 0.0;
            double endArclength = 0.0;
        };
        std::vector<SegmentJob> segmentJobs;
        for (const FiberPolyline* fiber : fibers) {
            if (!fiber || excluded.find(fiber->id) != excluded.end() ||
                fiber->points.size() < 2) {
                continue;
            }
            const auto lengths = cumulativeArclengths(*fiber);
            for (size_t i = 1; i < fiber->points.size(); ++i) {
                segmentJobs.push_back(SegmentJob{
                    fiber,
                    i,
                    lengths[i - 1],
                    lengths[i]});
            }
        }

        if (progressCallback) {
            progressCallback(FiberSideStripProgressPhase::FiberSegments,
                             0,
                             segmentJobs.size());
        }
        if (!segmentJobs.empty()) {
            const size_t jobsPerChunk =
                std::clamp<size_t>(segmentJobs.size() / 256, 1, 64);
            const size_t chunkCount =
                (segmentJobs.size() + jobsPerChunk - 1) / jobsPerChunk;
            std::vector<std::vector<FiberSideStripIntersection>> chunkHits(chunkCount);
            const cv::Vec3d padVec{pad, pad, pad};

            const bool segOk = runChunkedPhase(
                chunkCount,
                segmentJobs.size(),
                options.workerThreads,
                16,
                FiberSideStripProgressPhase::FiberSegments,
                progressCallback,
                cancelCallback,
                [&](size_t chunk,
                    std::atomic<bool>& cancelled,
                    std::vector<TaggedIntersection>& scratch) -> size_t {
                    const size_t beginJob = chunk * jobsPerChunk;
                    const size_t endJob = std::min(segmentJobs.size(), beginJob + jobsPerChunk);
                    auto& out = chunkHits[chunk];

                    for (size_t jobIndex = beginJob; jobIndex < endJob; ++jobIndex) {
                        if (cancelCallback && cancelCallback()) {
                            cancelled.store(true, std::memory_order_relaxed);
                            return 0;
                        }
                        const SegmentJob& job = segmentJobs[jobIndex];
                        const FiberPolyline* fiber = job.fiber;
                        if (!fiber || job.pointIndex == 0 ||
                            job.pointIndex >= fiber->points.size()) {
                            continue;
                        }
                        const cv::Vec3d a = fiber->points[job.pointIndex - 1];
                        const cv::Vec3d b = fiber->points[job.pointIndex];
                        if (!finitePoint(a) || !finitePoint(b)) {
                            continue;
                        }
                        const cv::Vec3d segment = b - a;
                        const double segmentLength = norm(segment);
                        if (!std::isfinite(segmentLength) || segmentLength <= kEpsilon) {
                            continue;
                        }

                        scratch.clear();
                        const cv::Vec3d segBoxMin = componentMin(a, b) - padVec;
                        const cv::Vec3d segBoxMax = componentMax(a, b) + padVec;

                        if (!segmentBoxIntersectsBlock(
                                segBoxMin, segBoxMax, gridIndex.rootBounds, pad)) {
                            continue;
                        }

                        for (const SuperBlock& super : gridIndex.superBlocks) {
                            if (!segmentBoxIntersectsBlock(segBoxMin, segBoxMax, super.bounds, pad)) {
                                continue;
                            }
                            const size_t macroEnd = super.firstMacro + super.macroCount;
                            for (size_t macIdx = super.firstMacro; macIdx < macroEnd; ++macIdx) {
                                const MacroBlock& macro = gridIndex.macroBlocks[macIdx];
                                if (!segmentBoxIntersectsBlock(
                                        segBoxMin, segBoxMax, macro.bounds, pad)) {
                                    continue;
                                }
                                const size_t microEnd = macro.firstMicro + macro.microCount;
                                for (size_t mi = macro.firstMicro; mi < microEnd; ++mi) {
                                    const MicroBlock& mb = gridIndex.microBlocks[mi];
                                    if (!segmentBoxIntersectsBlock(
                                            segBoxMin, segBoxMax, mb.bounds, pad)) {
                                        continue;
                                    }
                                    uint64_t quadMask = mb.tri0Mask | mb.tri1Mask;
                                    while (quadMask != 0) {
                                        const unsigned bit =
                                            static_cast<unsigned>(std::countr_zero(quadMask));
                                        quadMask &= (quadMask - 1);

                                        const int row = mb.r0 + static_cast<int>(bit / kMicroDim);
                                        const int col = mb.c0 + static_cast<int>(bit % kMicroDim);
                                        const cv::Vec3d p00 = toVec3d(points(row, col));
                                        const cv::Vec3d p11 = toVec3d(points(row + 1, col + 1));
                                        const double r0d = static_cast<double>(row);
                                        const double r1d = static_cast<double>(row + 1);
                                        const double c0d = static_cast<double>(col);
                                        const double c1d = static_cast<double>(col + 1);

                                        if (((mb.tri0Mask >> bit) & uint64_t{1}) != 0) {
                                            const cv::Vec3d p10 = toVec3d(points(row + 1, col));
                                            if (segmentBoxIntersectsTriangle(
                                                    segBoxMin, segBoxMax, p00, p10, p11, pad)) {
                                                if (cancelCallback && cancelCallback()) {
                                                    cancelled.store(true, std::memory_order_relaxed);
                                                    return 0;
                                                }
                                                const StripTriangle tri{
                                                    p00, p10, p11,
                                                    {r0d, c0d}, {r1d, c0d}, {r1d, c1d}};
                                                const auto hit = intersectLineTriangle(
                                                    a, segment, tri, std::make_pair(0.0, 1.0));
                                                if (hit) {
                                                    const double arclength =
                                                        job.startArclength +
                                                        (job.endArclength - job.startArclength) *
                                                            hit->lineParameter;
                                                    FiberSideStripIntersection item;
                                                    item.fiberId = fiber->id;
                                                    item.generation = fiber->generation;
                                                    item.segmentIndex =
                                                        static_cast<int>(job.pointIndex - 1);
                                                    item.arclength = arclength;
                                                    item.point = hit->point;
                                                    item.stripRow = hit->uv[0];
                                                    item.stripCol = hit->uv[1];
                                                    item.distance = arclength;
                                                    item.source =
                                                        FiberSideStripIntersectionSource::FiberSegment;
                                                    scratch.push_back(TaggedIntersection{
                                                        makeTriangleOrderKey(
                                                            row, col, gridIndex.quadCols, 0),
                                                        item});
                                                }
                                            }
                                        }
                                        if (((mb.tri1Mask >> bit) & uint64_t{1}) != 0) {
                                            const cv::Vec3d p01 = toVec3d(points(row, col + 1));
                                            if (segmentBoxIntersectsTriangle(
                                                    segBoxMin, segBoxMax, p00, p11, p01, pad)) {
                                                if (cancelCallback && cancelCallback()) {
                                                    cancelled.store(true, std::memory_order_relaxed);
                                                    return 0;
                                                }
                                                const StripTriangle tri{
                                                    p00, p11, p01,
                                                    {r0d, c0d}, {r1d, c1d}, {r0d, c1d}};
                                                const auto hit = intersectLineTriangle(
                                                    a, segment, tri, std::make_pair(0.0, 1.0));
                                                if (hit) {
                                                    const double arclength =
                                                        job.startArclength +
                                                        (job.endArclength - job.startArclength) *
                                                            hit->lineParameter;
                                                    FiberSideStripIntersection item;
                                                    item.fiberId = fiber->id;
                                                    item.generation = fiber->generation;
                                                    item.segmentIndex =
                                                        static_cast<int>(job.pointIndex - 1);
                                                    item.arclength = arclength;
                                                    item.point = hit->point;
                                                    item.stripRow = hit->uv[0];
                                                    item.stripCol = hit->uv[1];
                                                    item.distance = arclength;
                                                    item.source =
                                                        FiberSideStripIntersectionSource::FiberSegment;
                                                    scratch.push_back(TaggedIntersection{
                                                        makeTriangleOrderKey(
                                                            row, col, gridIndex.quadCols, 1),
                                                        item});
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        flushSortedTaggedHits(scratch, out);
                    }
                    return endJob - beginJob;
                });

            if (!segOk) {
                return {};
            }

            size_t totalSegHits = 0;
            for (const auto& local : chunkHits) {
                totalSegHits += local.size();
            }
            intersections.reserve(intersections.size() + totalSegHits);
            for (auto& local : chunkHits) {
                intersections.insert(intersections.end(),
                                     std::make_move_iterator(local.begin()),
                                     std::make_move_iterator(local.end()));
            }
            if (progressCallback) {
                progressCallback(FiberSideStripProgressPhase::FiberSegments,
                                 segmentJobs.size(),
                                 segmentJobs.size());
            }
        }
    }

    if (progressCallback) {
        progressCallback(FiberSideStripProgressPhase::Deduplicate, 0, intersections.size());
    }
    std::sort(intersections.begin(), intersections.end(), [](const auto& a, const auto& b) {
        if (a.source != b.source) {
            return static_cast<int>(a.source) < static_cast<int>(b.source);
        }
        if (a.fiberId != b.fiberId) return a.fiberId < b.fiberId;
        if (a.stripCol != b.stripCol) return a.stripCol < b.stripCol;
        if (a.stripRow != b.stripRow) return a.stripRow < b.stripRow;
        return a.arclength < b.arclength;
    });

    const double stripDistance =
        std::isfinite(options.deduplicateStripDistance) && options.deduplicateStripDistance > 0.0
            ? options.deduplicateStripDistance
            : 0.0;
    std::vector<FiberSideStripIntersection> clustered;
    clustered.reserve(intersections.size());

    FiberSideStripIntersectionSource currentSource =
        FiberSideStripIntersectionSource::FiberSegment;
    uint64_t currentFiberId = 0;
    size_t winStart = 0;
    bool hasGroup = false;

    for (const auto& intersection : intersections) {
        if (!hasGroup ||
            intersection.source != currentSource ||
            intersection.fiberId != currentFiberId) {
            currentSource = intersection.source;
            currentFiberId = intersection.fiberId;
            winStart = clustered.size();
            hasGroup = true;
        }

        while (winStart < clustered.size() &&
               std::abs(clustered[winStart].stripCol - intersection.stripCol) > stripDistance) {
            ++winStart;
        }

        bool duplicate = false;
        if (intersection.source == FiberSideStripIntersectionSource::BranchLink) {
            for (size_t j = winStart; j < clustered.size(); ++j) {
                const auto& kept = clustered[j];
                if (!sameBranchLinkProjection(kept, intersection)) {
                    continue;
                }
                if (std::abs(kept.stripRow - intersection.stripRow) <= stripDistance &&
                    std::abs(kept.stripCol - intersection.stripCol) <= stripDistance) {
                    duplicate = true;
                    break;
                }
            }
        } else {
            for (size_t j = winStart; j < clustered.size(); ++j) {
                const auto& kept = clustered[j];
                if (std::abs(kept.stripRow - intersection.stripRow) <= stripDistance &&
                    std::abs(kept.stripCol - intersection.stripCol) <= stripDistance) {
                    duplicate = true;
                    break;
                }
            }
        }
        if (!duplicate) {
            clustered.push_back(intersection);
        }
    }

    if (progressCallback) {
        progressCallback(FiberSideStripProgressPhase::Deduplicate,
                         intersections.size(),
                         intersections.size());
    }
    auto filtered =
        keepNearestBranchLinkProjections(std::move(clustered), options.branchLinks.size());
    if (options.maxResults > 0 && filtered.size() > options.maxResults) {
        filtered.resize(options.maxResults);
    }
    return filtered;
}

} // namespace vc::fiber_tracer
