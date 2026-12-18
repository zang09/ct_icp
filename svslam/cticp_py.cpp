// [svslam] Python binding of the official CT-ICP (tag icra_2022) odometry with an external plane-source hook.
// The YAML parser is the official slam.cpp read_config (included verbatim, its main renamed), and the per-scan
// preprocessing replicates the baseline driver run_window.cpp (= official KITTI loader read_kitti_pointcloud).
#define main slam_main_unused
#include "slam.cpp"
#undef main

#include <pybind11/pybind11.h>
#include <pybind11/eigen.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <mutex>
#include <cstring>
#include <atomic>

namespace py = pybind11;
using RowF = Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

struct PyOdometry {
    ct_icp::SLAMOptions options;   // keeps OdometryOptions alive for the odometry
    std::unique_ptr<ct_icp::Odometry> odom;
    int n_registered = 0;

    explicit PyOdometry(const std::string &config) {
        options = read_config(config);
        odom = std::make_unique<ct_icp::Odometry>(&options.odometry_options);
    }

    // scan: (N, >=3) float32 LiDAR points (KITTI .bin layout). kitti: official z > -5 cut. vcorr_deg < 0: none.
    py::dict Register(const Eigen::Ref<const RowF> &scan, bool kitti, double vcorr_deg) {
        const auto &dopt = options.dataset_options;
        std::vector<Point3D> frame;
        frame.reserve(scan.rows());
        for (int i = 0; i < scan.rows(); ++i) {
            Point3D p;
            p.raw_pt = Eigen::Vector3d(scan(i, 0), scan(i, 1), scan(i, 2));
            p.pt = p.raw_pt;
            double r = p.raw_pt.norm();
            if (r > dopt.min_dist_lidar_center && r < dopt.max_dist_lidar_center && (!kitti || p.raw_pt[2] > -5.0))
                frame.push_back(p);
        }
        for (auto &p: frame) p.alpha_timestamp = 1.0;
        if (vcorr_deg >= 0) {   // [cc] Rodrigues in closed form (= AngleAxis about normalize(p x z), raw_pt == pt here)
            const double th = vcorr_deg * M_PI / 180.0, ct = std::cos(th), st = std::sin(th);
            for (auto &p: frame) {
                Eigen::Vector3d rv = p.pt.cross(Eigen::Vector3d(0., 0., 1.));
                rv.normalize();
                Eigen::Vector3d x = p.pt;
                Eigen::Vector3d y = ct * x + st * rv.cross(x) + (1.0 - ct) * rv.dot(x) * rv;
                p.raw_pt = y; p.pt = y;
            }
        }
        for (auto &p: frame) p.timestamp = n_registered + p.alpha_timestamp;
        n_registered++;
        ct_icp::Odometry::RegistrationSummary summary;
        {   // [rt3] release the GIL while CT-ICP runs (the plane hook re-acquires it): a Python thread (cell insertion) runs in parallel
            py::gil_scoped_release rel;
            summary = odom->RegisterFrame(frame);
        }
        const auto &tf = summary.frame;
        Eigen::Matrix4d E = Eigen::Matrix4d::Identity(), B = Eigen::Matrix4d::Identity();
        E.block<3, 3>(0, 0) = tf.end_R; E.block<3, 1>(0, 3) = tf.end_t;
        B.block<3, 3>(0, 0) = tf.begin_R; B.block<3, 1>(0, 3) = tf.begin_t;
        py::dict d;
        d["end"] = E; d["begin"] = B; d["success"] = summary.success;
        d["attempts"] = summary.number_of_attempts; d["residuals"] = summary.number_of_residuals;
        d["keypoints"] = summary.sample_size; d["robust_level"] = summary.robust_level;
        d["n_input"] = (int) frame.size();
        return d;
    }

    // Official plane source at arbitrary world points with the current map and options (index_frame selects init regime)
    py::tuple Native(const Eigen::MatrixXd &P, int index_frame) const {
        Eigen::MatrixXd q, n; Eigen::VectorXd w;
        ct_icp::NativePlanes(odom->Options().ct_icp_options, odom->VoxelMap(), P, index_frame, q, n, w);
        return py::make_tuple(q, n, w);
    }

    Eigen::MatrixXd LocalMap() const {
        auto pts = odom->GetLocalMap();
        Eigen::MatrixXd M((int) pts.size(), 3);
        for (int i = 0; i < (int) pts.size(); ++i) M.row(i) = pts[i].transpose();
        return M;
    }
};

// [rt2] set_native(False): the official planes are not computed for the hook (zeros passed); the caller guarantees it does
// not use them (S-NDT real-time tracker: native planes only before its cell table exists). Default True = unchanged.
static bool g_native = true;

// [cc] the S-NDT cell table hook in C++: reads the tracker's numpy cell tables (main, delta) in place under g_cell_mu;
// the Python side updates them under the same mutex (cells_lock / set_cells / cells_unlock). Same formula as
// svslam/rttrack.py hook: X = W P (float32), key = cell of X on the svslam lattice, observed cell (n >= 6) of the first
// table holding it -> q = W^-1 mu, n = R^T nrm, w = 0.9 a2D^2 + 0.1 exp(-|q - p| / 10), w = 0 elsewhere.
struct CellTab { const int64_t *key = nullptr; const double *n = nullptr; const float *mu = nullptr; const float *nrm = nullptr;
                 const double *a2d = nullptr; long N = 0; };
static std::mutex g_cell_mu;
static CellTab g_tab[2];
static py::object g_keep[2][5];
static double g_W[16]; static float g_o[3]; static float g_c = 0.5f;
static std::atomic<long> g_used{0}, g_all{0};
static const long CB = 1L << 20;

static void CellQuery(const Eigen::MatrixXd &P, Eigen::MatrixXd &q, Eigen::MatrixXd &n, Eigen::VectorXd &w) {
    const int N = (int) P.rows();
    q = Eigen::MatrixXd::Zero(N, 3); n = Eigen::MatrixXd::Zero(N, 3); w = Eigen::VectorXd::Zero(N);
    std::lock_guard<std::mutex> lk(g_cell_mu);
    long used = 0;
    for (int k = 0; k < N; ++k) {
        double X[3];
        for (int a = 0; a < 3; ++a) X[a] = g_W[a * 4 + 0] * P(k, 0) + g_W[a * 4 + 1] * P(k, 1) + g_W[a * 4 + 2] * P(k, 2) + g_W[a * 4 + 3];
        long ijk[3];
        for (int a = 0; a < 3; ++a) {
            float xf = (float) X[a];
            float u = (xf - g_o[a]) / g_c;
            long v = (long) std::floor(u);
            ijk[a] = std::min(std::max(v, 0L), CB - 1);
        }
        int64_t key = (ijk[0] * CB + ijk[1]) * CB + ijk[2];
        double mu[3] = {0, 0, 0}, nr[3] = {0, 0, 0}, a2 = 0; bool ok = false;
        for (int t = 0; t < 2 && !ok; ++t) {
            const CellTab &T = g_tab[t];
            if (T.N == 0) continue;
            const int64_t *lo = std::lower_bound(T.key, T.key + T.N, key);
            long j = std::min((long) (lo - T.key), T.N - 1);
            if (T.key[j] == key && T.n[j] >= 6.0) {
                for (int a = 0; a < 3; ++a) { mu[a] = (double) T.mu[3 * j + a]; nr[a] = (double) T.nrm[3 * j + a]; }
                a2 = T.a2d[j]; ok = true;
            }
        }
        // q = (mu - t) @ R  (R = W[:3,:3], t = W[:3,3]);  n = nr @ R
        for (int b = 0; b < 3; ++b) {
            double sq = 0, sn = 0;
            for (int a = 0; a < 3; ++a) { sq += (mu[a] - g_W[a * 4 + 3]) * g_W[a * 4 + b]; sn += nr[a] * g_W[a * 4 + b]; }
            q(k, b) = sq; n(k, b) = sn;
        }
        if (ok) {
            double d = std::sqrt((q(k, 0) - P(k, 0)) * (q(k, 0) - P(k, 0)) + (q(k, 1) - P(k, 1)) * (q(k, 1) - P(k, 1)) + (q(k, 2) - P(k, 2)) * (q(k, 2) - P(k, 2)));
            w[k] = 0.9 * a2 * a2 + 0.1 * std::exp(-d / (0.5 * 20));
            used++;
        }
    }
    g_used += used; g_all += N;
}

// hook(P, index_frame, nq, nn, nw) -> (q, n, w); nq/nn/nw = official planes at P (with the options in force)
static void SetHook(py::object f) {
    if (f.is_none()) {
        ct_icp::GetPlaneHook() = nullptr;
        return;
    }
    ct_icp::GetPlaneHook() = [f](const Eigen::MatrixXd &P, int index_frame, const ct_icp::CTICPOptions &o,
                                 const ct_icp::VoxelHashMap &m, Eigen::MatrixXd &q, Eigen::MatrixXd &n,
                                 Eigen::VectorXd &w) {
        Eigen::MatrixXd nq, nn; Eigen::VectorXd nw;
        if (g_native)
            ct_icp::NativePlanes(o, m, P, index_frame, nq, nn, nw);
        else {
            nq = Eigen::MatrixXd::Zero(P.rows(), 3); nn = Eigen::MatrixXd::Zero(P.rows(), 3); nw = Eigen::VectorXd::Zero(P.rows());
        }
        py::gil_scoped_acquire gil;
        py::tuple r = f(P, index_frame, nq, nn, nw);
        q = r[0].cast<Eigen::MatrixXd>();
        n = r[1].cast<Eigen::MatrixXd>();
        w = r[2].cast<Eigen::VectorXd>();
    };
}


// [loop3] exact rigid re-transform of anchor-store rows (node sums about the node centre, float32, symmetric second
// moments packed xx xy xz yy yz zz), re-key by the new mean (float32 floor, as OwnCells.keys), and hash-merge:
//   (1) per (anchor, new key) local rows (the store), (2) per new key global sums (the lookup table input).
// Multithreaded with thread-local hash maps merged at the end. Fields fn/fw/fs/fss/fv (camera-view accumulator) optional.
#include <unordered_map>
#include <thread>
#include <vector>
#include <cmath>
#include <algorithm>
struct XAcc { double n = 0, s[3] = {0, 0, 0}, ss[9] = {0}, v[3] = {0, 0, 0}, fn = 0, fw = 0, fs[3] = {0, 0, 0}, fss[9] = {0}, fv[3] = {0, 0, 0}; };
static inline void xacc_add(XAcc &a, const XAcc &b) {
    a.n += b.n; a.fn += b.fn; a.fw += b.fw;
    for (int i = 0; i < 3; ++i) { a.s[i] += b.s[i]; a.v[i] += b.v[i]; a.fs[i] += b.fs[i]; a.fv[i] += b.fv[i]; }
    for (int i = 0; i < 9; ++i) { a.ss[i] += b.ss[i]; a.fss[i] += b.fss[i]; }
}
struct PairHash { size_t operator()(const std::pair<int64_t, int32_t> &p) const { return std::hash<int64_t>()(p.first * 1000003LL + p.second); } };

static py::tuple XformMerge(py::array_t<int32_t> anchor, py::array_t<int64_t> key, py::array_t<float> n, py::array_t<float> s, py::array_t<float> ss,
                            py::array_t<float> v, py::array_t<float> fn, py::array_t<float> fw, py::array_t<float> fs, py::array_t<float> fss,
                            py::array_t<float> fv, py::array_t<double> Dar, py::array_t<float> o, float c, int nthreads, bool want_store) {
    const long N = anchor.shape(0); const bool F = fn.size() > 0;
    auto A = anchor.unchecked<1>(); auto K = key.unchecked<1>(); auto Nn = n.unchecked<1>(); auto S = s.unchecked<2>(); auto SS = ss.unchecked<2>();
    auto V = v.unchecked<2>(); auto D = Dar.unchecked<3>(); auto O = o.unchecked<1>();
    // stride-safe contiguous copies of the camera-view fields (row-major float32)
    std::vector<float> vfn, vfw, vfs, vfss, vfv;
    if (F) {
        auto a1 = fn.unchecked<1>(); auto a2 = fw.unchecked<1>(); auto a3 = fs.unchecked<2>(); auto a4 = fss.unchecked<2>(); auto a5 = fv.unchecked<2>();
        vfn.resize(N); vfw.resize(N); vfs.resize(3 * N); vfss.resize(6 * N); vfv.resize(3 * N);
        for (long i = 0; i < N; ++i) {
            vfn[i] = a1(i); vfw[i] = a2(i);
            for (int r = 0; r < 3; ++r) { vfs[3 * i + r] = a3(i, r); vfv[3 * i + r] = a5(i, r); }
            for (int q = 0; q < 6; ++q) vfss[6 * i + q] = a4(i, q);
        }
    }
    const float *pfn = F ? vfn.data() : nullptr, *pfw = F ? vfw.data() : nullptr, *pfs = F ? vfs.data() : nullptr, *pfss = F ? vfss.data() : nullptr, *pfv = F ? vfv.data() : nullptr;
    const long CB = 1L << 20; const long nD = Dar.shape(0);
    nthreads = std::max(1, nthreads);
    // pass 1 (parallel): per-row transform (kept as compact per-row results) and new key
    auto rowx = [&](long i, XAcc &x, int64_t &nk) {
            const int64_t k = K(i); const long ix = k / (CB * CB), iy = (k / CB) % CB, iz = k % CB;
            const double cc[3] = {(double) O(0) + (ix + 0.5) * c, (double) O(1) + (iy + 0.5) * c, (double) O(2) + (iz + 0.5) * c};
            long ai = A(i); if (ai >= nD) ai = nD - 1;
            double R[9], t[3];
            for (int r = 0; r < 3; ++r) { for (int q = 0; q < 3; ++q) R[r * 3 + q] = D(ai, r, q); t[r] = D(ai, r, 3); }
            auto glob = [&](double nn, const float *sl, const float *sp, double *sg, double *ssg) {
                double S9[9] = {sp[0], sp[1], sp[2], sp[1], sp[3], sp[4], sp[2], sp[4], sp[5]};
                for (int r = 0; r < 3; ++r) sg[r] = sl[r] + nn * cc[r];
                for (int r = 0; r < 3; ++r) for (int q = 0; q < 3; ++q) ssg[r * 3 + q] = S9[r * 3 + q] + sl[r] * cc[q] + cc[r] * sl[q] + nn * cc[r] * cc[q];
            };
            auto xf = [&](double nn, const double *sg, const double *ssg, double *so, double *sso) {
                double Rs[3];
                for (int r = 0; r < 3; ++r) Rs[r] = R[r * 3] * sg[0] + R[r * 3 + 1] * sg[1] + R[r * 3 + 2] * sg[2];
                for (int r = 0; r < 3; ++r) so[r] = Rs[r] + nn * t[r];
                double RS[9];
                for (int r = 0; r < 3; ++r) for (int q = 0; q < 3; ++q) RS[r * 3 + q] = R[r * 3] * ssg[q] + R[r * 3 + 1] * ssg[3 + q] + R[r * 3 + 2] * ssg[6 + q];
                for (int r = 0; r < 3; ++r) for (int q = 0; q < 3; ++q)
                    sso[r * 3 + q] = RS[r * 3] * R[q * 3] + RS[r * 3 + 1] * R[q * 3 + 1] + RS[r * 3 + 2] * R[q * 3 + 2] + Rs[r] * t[q] + t[r] * Rs[q] + nn * t[r] * t[q];
            };
            double sg[3], ssg[9];
            x = XAcc(); x.n = Nn(i);
            float sl[3] = {S(i, 0), S(i, 1), S(i, 2)}; float sp[6]; for (int q = 0; q < 6; ++q) sp[q] = SS(i, q);
            glob(x.n, sl, sp, sg, ssg); xf(x.n, sg, ssg, x.s, x.ss);
            for (int r = 0; r < 3; ++r) x.v[r] = R[r * 3] * V(i, 0) + R[r * 3 + 1] * V(i, 1) + R[r * 3 + 2] * V(i, 2);
            if (F) {
                x.fn = pfn[i]; x.fw = pfw[i];
                float fl[3] = {pfs[3 * i], pfs[3 * i + 1], pfs[3 * i + 2]}; float fp[6]; for (int q = 0; q < 6; ++q) fp[q] = pfss[6 * i + q];
                double fg[3], ffg[9]; glob(x.fw, fl, fp, fg, ffg); xf(x.fw, fg, ffg, x.fs, x.fss);
                for (int r = 0; r < 3; ++r) x.fv[r] = R[r * 3] * pfv[3 * i] + R[r * 3 + 1] * pfv[3 * i + 1] + R[r * 3 + 2] * pfv[3 * i + 2];
            }
            long ijk[3];
            for (int r = 0; r < 3; ++r) {
                double m = x.n > 0 ? x.s[r] / std::max(x.n, 1e-12) : x.fs[r] / std::max(x.fw, 1e-12);
                float u = ((float) m - O(r)) / c; long w = (long) std::floor(u); ijk[r] = std::min(std::max(w, 0L), CB - 1);
            }
            nk = (ijk[0] * CB + ijk[1]) * CB + ijk[2];
    };
    std::vector<int64_t> NK(N);
    std::vector<long> idx(N);
    {
        py::gil_scoped_release rel;
        std::vector<std::thread> ths; const long step = (N + nthreads - 1) / nthreads;
        for (int th = 0; th < nthreads; ++th) {
            long b = th * step, e = std::min(N, b + step); if (b >= e) continue;
            ths.emplace_back([&, b, e]() { XAcc x; for (long i = b; i < e; ++i) { rowx(i, x, NK[i]); idx[i] = i; } });
        }
        for (auto &t : ths) t.join();
        // sort row indices by (new key, anchor): per-thread sorts + k-way merge via std::inplace_merge
        auto cmp = [&](long a, long b) { return NK[a] != NK[b] ? NK[a] < NK[b] : A(a) < A(b); };
        std::vector<std::thread> ts; std::vector<long> bnd;
        for (int th = 0; th <= nthreads; ++th) bnd.push_back(std::min(N, th * step));
        for (int th = 0; th < nthreads; ++th) if (bnd[th] < bnd[th + 1]) ts.emplace_back([&, th]() { std::sort(idx.begin() + bnd[th], idx.begin() + bnd[th + 1], cmp); });
        for (auto &t : ts) t.join();
        for (int w = 1; w < nthreads; w *= 2)
            for (int th = 0; th + w < nthreads; th += 2 * w)
                std::inplace_merge(idx.begin() + bnd[th], idx.begin() + bnd[th + w], idx.begin() + bnd[std::min(nthreads, th + 2 * w)], cmp);
    }
    // segments: global = new key; store = (new key, anchor)
    std::vector<long> gs, ss_;
    for (long j = 0; j < N; ++j) {
        if (j == 0 || NK[idx[j]] != NK[idx[j - 1]]) gs.push_back(j);
        if (j == 0 || NK[idx[j]] != NK[idx[j - 1]] || A(idx[j]) != A(idx[j - 1])) ss_.push_back(j);
    }
    gs.push_back(N); ss_.push_back(N);
    if (!want_store) { ss_.assign({0, 0}); }   // [loop3] region: global rows only
    const long M = gs.size() - 1, P = ss_.size() - 1;
    std::vector<XAcc> GA(M), SA(P); std::vector<int64_t> gk(M); std::vector<std::pair<int64_t, int32_t>> sk(P);
    {
        py::gil_scoped_release rel;
        std::vector<std::thread> ths; const long stp = (P + nthreads - 1) / nthreads;
        for (int th = 0; th < nthreads; ++th) {   // store segments in parallel (recompute the row transform: no per-row buffer)
            long b = th * stp, e = std::min(P, b + stp); if (b >= e) continue;
            ths.emplace_back([&, b, e]() {
                XAcc x; int64_t nk;
                for (long q = b; q < e; ++q) { for (long j = ss_[q]; j < ss_[q + 1]; ++j) { rowx(idx[j], x, nk); xacc_add(SA[q], x); } sk[q] = {NK[idx[ss_[q]]], (int32_t) A(idx[ss_[q]])}; }
            });
        }
        for (auto &t : ths) t.join();
        if (want_store) {
            long q = 0;   // global = sum of its store segments
            for (long g = 0; g < M; ++g) { gk[g] = NK[idx[gs[g]]]; while (q < P && ss_[q] < gs[g + 1]) { xacc_add(GA[g], SA[q]); ++q; } }
        } else {
            std::vector<std::thread> tg; const long sg_ = (M + nthreads - 1) / nthreads;
            for (int th = 0; th < nthreads; ++th) {
                long b = th * sg_, e = std::min(M, b + sg_); if (b >= e) continue;
                tg.emplace_back([&, b, e]() { XAcc x; int64_t nk; for (long g = b; g < e; ++g) { gk[g] = NK[idx[gs[g]]]; for (long j = gs[g]; j < gs[g + 1]; ++j) { rowx(idx[j], x, nk); xacc_add(GA[g], x); } } });
            }
            for (auto &t : tg) t.join();
        }
    }
    // global rows sorted by key (float64 sums), store rows sorted by (key, anchor) (local float32 about the new centre)
    py::array_t<int64_t> okey(M); py::array_t<double> on(M), os({M, 3L}), oss({M, 3L, 3L}), ov({M, 3L}), ofn(M), ofw(M), ofs({M, 3L}), ofss({M, 3L, 3L}), ofv({M, 3L});
    {
        auto ok_ = okey.mutable_unchecked<1>(); auto on_ = on.mutable_unchecked<1>(); auto os_ = os.mutable_unchecked<2>(); auto oss_ = oss.mutable_unchecked<3>();
        auto ov_ = ov.mutable_unchecked<2>(); auto ofn_ = ofn.mutable_unchecked<1>(); auto ofw_ = ofw.mutable_unchecked<1>(); auto ofs_ = ofs.mutable_unchecked<2>();
        auto ofss_ = ofss.mutable_unchecked<3>(); auto ofv_ = ofv.mutable_unchecked<2>();
        for (long j = 0; j < M; ++j) {
            const XAcc &x = GA[j]; ok_(j) = gk[j]; on_(j) = x.n; ofn_(j) = x.fn; ofw_(j) = x.fw;
            for (int r = 0; r < 3; ++r) { os_(j, r) = x.s[r]; ov_(j, r) = x.v[r]; ofs_(j, r) = x.fs[r]; ofv_(j, r) = x.fv[r]; for (int q = 0; q < 3; ++q) { oss_(j, r, q) = x.ss[r * 3 + q]; ofss_(j, r, q) = x.fss[r * 3 + q]; } }
        }
    }
    py::array_t<int32_t> sa(P); py::array_t<int64_t> skey(P); py::array_t<float> sn(P), ss3({P, 3L}), ss6({P, 6L}), sv({P, 3L}), sfn(P), sfw(P), sfs({P, 3L}), sfss({P, 6L}), sfv({P, 3L});
    {
        auto sa_ = sa.mutable_unchecked<1>(); auto sk_ = skey.mutable_unchecked<1>(); auto sn_ = sn.mutable_unchecked<1>(); auto s3_ = ss3.mutable_unchecked<2>();
        auto s6_ = ss6.mutable_unchecked<2>(); auto sv_ = sv.mutable_unchecked<2>(); auto sfn_ = sfn.mutable_unchecked<1>(); auto sfw_ = sfw.mutable_unchecked<1>();
        auto sfs_ = sfs.mutable_unchecked<2>(); auto sfss_ = sfss.mutable_unchecked<2>(); auto sfv_ = sfv.mutable_unchecked<2>();
        const int iu[6][2] = {{0, 0}, {0, 1}, {0, 2}, {1, 1}, {1, 2}, {2, 2}};
        for (long j = 0; j < P; ++j) {
            const XAcc &x = SA[j]; const int64_t k = sk[j].first; sk_(j) = k; sa_(j) = sk[j].second;
            const long ix = k / (CB * CB), iy = (k / CB) % CB, iz = k % CB;
            const double cc[3] = {(double) O(0) + (ix + 0.5) * c, (double) O(1) + (iy + 0.5) * c, (double) O(2) + (iz + 0.5) * c};
            auto loc = [&](double nn, const double *sg, const double *ssg, float *lo3, float *lo6) {
                double sl[3]; for (int r = 0; r < 3; ++r) sl[r] = sg[r] - nn * cc[r];
                for (int r = 0; r < 3; ++r) lo3[r] = (float) sl[r];
                for (int q = 0; q < 6; ++q) { int a = iu[q][0], b = iu[q][1]; lo6[q] = (float) (ssg[a * 3 + b] - sg[a] * cc[b] - cc[a] * sg[b] + nn * cc[a] * cc[b]); }
            };
            float l3[3], l6[6]; loc(x.n, x.s, x.ss, l3, l6); sn_(j) = (float) x.n;
            for (int r = 0; r < 3; ++r) { s3_(j, r) = l3[r]; sv_(j, r) = (float) x.v[r]; } for (int q = 0; q < 6; ++q) s6_(j, q) = l6[q];
            float f3[3], f6[6]; loc(x.fw, x.fs, x.fss, f3, f6); sfn_(j) = (float) x.fn; sfw_(j) = (float) x.fw;
            for (int r = 0; r < 3; ++r) { sfs_(j, r) = f3[r]; sfv_(j, r) = (float) x.fv[r]; } for (int q = 0; q < 6; ++q) sfss_(j, q) = f6[q];
        }
    }
    py::dict G; G["key"] = okey; G["n"] = on; G["s"] = os; G["ss"] = oss; G["v"] = ov; G["fn"] = ofn; G["fw"] = ofw; G["fs"] = ofs; G["fss"] = ofss; G["fv"] = ofv;
    py::dict Sd; Sd["anchor"] = sa; Sd["key"] = skey; Sd["n"] = sn; Sd["s"] = ss3; Sd["ss"] = ss6; Sd["v"] = sv;
    if (F) { Sd["fn"] = sfn; Sd["fw"] = sfw; Sd["fs"] = sfs; Sd["fss"] = sfss; Sd["fv"] = sfv; }
    return py::make_tuple(G, Sd);
}


// [loop5] region install merge: rows of the old lookup tables (each sorted by key; fields given as a list of arrays, the
// first being the int64 key) whose node centre lies farther than R from pos are kept; the region rows (sorted, disjoint
// keys) are merged in; output = one sorted table (same fields, dtypes and trailing shapes). Row bytes copied with memcpy.
static py::list MergeRegion(py::list olds, py::list region, py::array_t<double> pos, double R, py::array_t<float> o, float c) {
    const long CB = 1L << 20; auto P = pos.unchecked<1>(); auto O = o.unchecked<1>();
    const size_t nf = py::len(region);
    std::vector<std::vector<py::array>> tabs;
    for (auto t : olds) { std::vector<py::array> v; for (auto a : t.cast<py::list>()) v.push_back(a.cast<py::array>()); tabs.push_back(v); }
    std::vector<py::array> reg; for (auto a : region) reg.push_back(a.cast<py::array>());
    tabs.push_back(reg); const int NT = tabs.size(); const int RI = NT - 1;
    std::vector<const int64_t *> K(NT); std::vector<long> N(NT);
    for (int t = 0; t < NT; ++t) { auto k = tabs[t][0].cast<py::array_t<int64_t>>(); K[t] = k.data(); N[t] = k.shape(0); tabs[t][0] = k; }
    std::vector<std::pair<int, long>> plan; plan.reserve(N[0] + (NT > 1 ? N[1] : 0) + N[RI]);
    {
        py::gil_scoped_release rel;
        std::vector<long> ix(NT, 0);
        auto keep = [&](int t, long i) {
            if (t == RI) return true;
            const int64_t k = K[t][i]; const long a = k / (CB * CB), b = (k / CB) % CB, cz = k % CB;
            const double dx = O(0) + (a + 0.5) * c - P(0), dy = O(1) + (b + 0.5) * c - P(1), dz = O(2) + (cz + 0.5) * c - P(2);
            return dx * dx + dy * dy + dz * dz > R * R;
        };
        for (int t = 0; t < NT; ++t) while (ix[t] < N[t] && !keep(t, ix[t])) ++ix[t];
        while (true) {
            int bt = -1;
            for (int t = 0; t < NT; ++t) if (ix[t] < N[t] && (bt < 0 || K[t][ix[t]] < K[bt][ix[bt]])) bt = t;
            if (bt < 0) break;
            plan.emplace_back(bt, ix[bt]); ++ix[bt];
            while (ix[bt] < N[bt] && !keep(bt, ix[bt])) ++ix[bt];
        }
    }
    const long M = plan.size(); py::list out;
    for (size_t f = 0; f < nf; ++f) {
        py::array a0 = tabs[RI][f]; std::vector<ssize_t> sh(a0.shape(), a0.shape() + a0.ndim()); sh[0] = M;
        py::array res(a0.dtype(), sh);
        std::vector<const char *> src(NT); std::vector<py::array> keepalive;
        for (int t = 0; t < NT; ++t) { py::array c_ = py::array::ensure(tabs[t][f], py::array::c_style); keepalive.push_back(c_); src[t] = (const char *) c_.data(); }
        const size_t rb = a0.itemsize() * (a0.ndim() > 1 ? a0.size() / std::max<ssize_t>(a0.shape(0), 1) : 1);
        char *dst = (char *) res.mutable_data();
        { py::gil_scoped_release rel; for (long j = 0; j < M; ++j) std::memcpy(dst + j * rb, src[plan[j].first] + plan[j].second * rb, rb); }
        out.append(res);
    }
    return out;
}

PYBIND11_MODULE(cticp_py, m) {
    py::class_<PyOdometry>(m, "Odometry")
            .def(py::init<const std::string &>())
            .def("register", &PyOdometry::Register, py::arg("scan"), py::arg("kitti"), py::arg("vcorr_deg"))
            .def("native", &PyOdometry::Native)
            .def("local_map", &PyOdometry::LocalMap);
    m.def("set_hook", &SetHook);
    m.def("clear_hook", []() { ct_icp::GetPlaneHook() = nullptr; });
    m.def("set_native", [](bool v) { g_native = v; });
    m.def("set_solver", [](int v) { ct_icp::GetRtSolver() = v; });
    m.def("set_map_update", [](bool v) { ct_icp::GetMapUpdate() = v; });   // [abl3]
    m.def("merge_region", &MergeRegion);   // [loop5]
    m.def("xform_merge", &XformMerge, py::arg("anchor"), py::arg("key"), py::arg("n"), py::arg("s"), py::arg("ss"), py::arg("v"), py::arg("fn"), py::arg("fw"), py::arg("fs"), py::arg("fss"), py::arg("fv"), py::arg("Dar"), py::arg("o"), py::arg("c"), py::arg("nthreads"), py::arg("want_store") = true);   // [loop3]
    m.def("map_size", [](PyOdometry &o) { return (long) o.odom->MapSize(); });
    // [cc] C++ cell table hook
    m.def("set_cell_frame", [](const Eigen::Matrix4d &W, const Eigen::Vector3f &o, float cc) {
        std::lock_guard<std::mutex> lk(g_cell_mu);
        for (int a = 0; a < 4; ++a) for (int b = 0; b < 4; ++b) g_W[a * 4 + b] = W(a, b);
        for (int a = 0; a < 3; ++a) g_o[a] = o[a];
        g_c = cc;
    });
    m.def("cells_lock", []() { py::gil_scoped_release rel; g_cell_mu.lock(); });
    m.def("cells_unlock", []() { g_cell_mu.unlock(); });
    m.def("set_cells", [](int t, py::array_t<int64_t, py::array::c_style> key, py::array_t<double, py::array::c_style> n,
                          py::array_t<float, py::array::c_style> mu, py::array_t<float, py::array::c_style> nrm,
                          py::array_t<double, py::array::c_style> a2d) {   // caller holds cells_lock; arrays kept alive here
        g_keep[t][0] = key; g_keep[t][1] = n; g_keep[t][2] = mu; g_keep[t][3] = nrm; g_keep[t][4] = a2d;
        CellTab T; T.N = (long) key.size();
        T.key = key.data(); T.n = n.data(); T.mu = mu.data(); T.nrm = nrm.data(); T.a2d = a2d.data();
        g_tab[t] = T;
    });
    m.def("cell_query", [](const Eigen::MatrixXd &P) {   // unit check
        Eigen::MatrixXd q, n; Eigen::VectorXd w;
        { py::gil_scoped_release rel; CellQuery(P, q, n, w); }
        return py::make_tuple(q, n, w);
    });
    m.def("use_cell_hook", [](bool on) {
        if (!on) { ct_icp::GetPlaneHook() = nullptr; return; }
        ct_icp::GetPlaneHook() = [](const Eigen::MatrixXd &P, int, const ct_icp::CTICPOptions &, const ct_icp::VoxelHashMap &,
                                    Eigen::MatrixXd &q, Eigen::MatrixXd &n, Eigen::VectorXd &w) { CellQuery(P, q, n, w); };
    });
    m.def("cell_stats", []() { long u = g_used.exchange(0), a = g_all.exchange(0); return py::make_tuple(u, a); });   // [gn] 0 Ceres, 1 Gauss-Newton, 2 check
    m.def("gn_check", []() {
        auto &c = ct_icp::GetGnCheck();
        py::dict d; d["max_dt"] = c.max_dt; d["max_drot_deg"] = c.max_drot_deg; d["mean_dt"] = c.n ? c.sum_dt / c.n : 0.0; d["n"] = c.n; d["fallback"] = c.fallback;
        c = ct_icp::GnCheck();
        return d;
    });
    m.def("prof", []() {   // [gn] per-phase seconds of the CT_ICP_CERES iterations since the last call (then reset)
        auto &p = ct_icp::GetIcpProf();
        py::dict d; d["transform"] = p.transform; d["hook"] = p.hook; d["build"] = p.build; d["reg"] = p.reg; d["solve"] = p.solve;
        d["other"] = p.other; d["iters"] = p.iters; d["frames"] = p.frames; d["gn"] = p.gn;
        p = ct_icp::IcpProf();
        return d;
    });
}
