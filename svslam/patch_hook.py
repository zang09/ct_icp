"""Add an external plane-source hook to CT-ICP (tag icra_2022) CT_ICP_CERES, leaving the solver unchanged.
usage: python3 patch_hook.py SRC_ROOT   (SRC_ROOT = copy of the repo; edits src/ct_icp/{ct_icp.hpp,ct_icp.cpp,odometry.hpp})"""
import sys

root = sys.argv[1] + "/src/ct_icp/"


def sub(path, old, new, count=1):
    s = open(root + path).read()
    assert s.count(old) == count, (path, old[:60], s.count(old))
    open(root + path, "w").write(s.replace(old, new))


# ---- header: hook type + native plane function
sub("ct_icp.hpp", "#include <unordered_map>\n", "#include <unordered_map>\n#include <functional>\n")
sub("ct_icp.hpp", """    ICPSummary CT_ICP_GN(const CTICPOptions &options,
                         const VoxelHashMap &voxels_map, std::vector<Point3D> &keypoints,
                         std::vector<TrajectoryFrame> &trajectory, int index_frame);
""", """    ICPSummary CT_ICP_GN(const CTICPOptions &options,
                         const VoxelHashMap &voxels_map, std::vector<Point3D> &keypoints,
                         std::vector<TrajectoryFrame> &trajectory, int index_frame);

    // [svslam] External plane source for CT_ICP_CERES. When set, it is called once per ICP iteration (main thread)
    // with the world keypoints P (N x 3), the frame index, the options in force (incl. robust-level changes) and the
    // CT-ICP voxel map; it fills q (N x 3 reference points), n (N x 3 unit normals) and w (N, final residual weight;
    // w <= 0 -> no residual). Normal orientation, the |(p - q).n| gate, the residual, loss, regularisers and solver
    // are the official ones, unchanged.
    using PlaneHook = std::function<void(const Eigen::MatrixXd &, int, const CTICPOptions &, const VoxelHashMap &,
                                         Eigen::MatrixXd &, Eigen::MatrixXd &, Eigen::VectorXd &)>;

    PlaneHook &GetPlaneHook();

    // [svslam] The official plane source of CT_ICP_CERES (search_neighbors + PCA + planarity/neighbourhood weight),
    // evaluated for arbitrary world points: plane source (a), and a bit-exact check of the hook path.
    void NativePlanes(const CTICPOptions &options, const VoxelHashMap &voxels_map, const Eigen::MatrixXd &P,
                      int index_frame, Eigen::MatrixXd &q, Eigen::MatrixXd &n, Eigen::VectorXd &w);
""")

# ---- odometry: read access to the voxel map (for plane source (a) at arbitrary points)
sub("odometry.hpp", """        [[nodiscard]] size_t MapSize() const;
""", """        [[nodiscard]] size_t MapSize() const;

        // [svslam] read access to the voxel map and options
        [[nodiscard]] const VoxelHashMap &VoxelMap() const { return voxel_map_; }

        [[nodiscard]] const OdometryOptions &Options() const { return options_; }
""")

# ---- implementation
sub("ct_icp.cpp", """    /* -------------------------------------------------------------------------------------------------------------- */
    ICPSummary CT_ICP_CERES(""", """    /* -------------------------------------------------------------------------------------------------------------- */
    PlaneHook &GetPlaneHook() {
        static PlaneHook hook;
        return hook;
    }

    void NativePlanes(const CTICPOptions &options, const VoxelHashMap &voxels_map, const Eigen::MatrixXd &P,
                      int index_frame, Eigen::MatrixXd &q, Eigen::MatrixXd &n, Eigen::VectorXd &w) {
        // identical to the keypoint loop of CT_ICP_CERES (same search, PCA, weight expression and order)
        const short nb_voxels_visited = index_frame < options.init_num_frames ? 2 : options.voxel_neighborhood;
        const int kMinNumNeighbors = options.min_number_neighbors;
        const int kThresholdCapacity = index_frame < options.init_num_frames ? 1 : options.threshold_voxel_occupancy;
        double lambda_weight = std::abs(options.weight_alpha);
        double lambda_neighborhood = std::abs(options.weight_neighborhood);
        const double kMaxPointToPlane = options.max_dist_to_plane_ct_icp;
        const double sum = lambda_weight + lambda_neighborhood;
        lambda_weight /= sum;
        lambda_neighborhood /= sum;
        const int N = (int) P.rows();
        q = Eigen::MatrixXd::Zero(N, 3);
        n = Eigen::MatrixXd::Zero(N, 3);
        w = Eigen::VectorXd::Zero(N);
#pragma omp parallel for num_threads(options.ls_num_threads)
        for (int k = 0; k < N; ++k) {
            Eigen::Vector3d pt = P.row(k).transpose();
            std::vector<Voxel> voxels;
            auto vector_neighbors = search_neighbors(voxels_map, pt, nb_voxels_visited, options.size_voxel_map,
                                                     options.max_number_neighbors, kThresholdCapacity,
                                                     options.estimate_normal_from_neighborhood ? nullptr : &voxels);
            if (vector_neighbors.size() < kMinNumNeighbors)
                continue;
            auto neighborhood = compute_neighborhood_distribution(vector_neighbors);
            double weight = std::pow(neighborhood.a2D, options.power_planarity);
            weight = lambda_weight * weight +
                     lambda_neighborhood * std::exp(-(vector_neighbors[0] -
                                                      pt).norm() / (kMaxPointToPlane * kMinNumNeighbors));
            q.row(k) = vector_neighbors[0].transpose();
            n.row(k) = neighborhood.normal.transpose();
            w[k] = weight;
        }
    }

    /* -------------------------------------------------------------------------------------------------------------- */
    ICPSummary CT_ICP_CERES(""")

sub("ct_icp.cpp", """        for (int iter(0); iter < num_iter_icp; iter++) {
            transform_keypoints();

            builder.InitProblem(keypoints.size() * options.num_closest_neighbors);
            builder.AddParameterBlocks(begin_quat, end_quat, begin_t, end_t);

            // Add Point-to-plane residuals
            int num_keypoints = keypoints.size();
            int num_threads = options.ls_num_threads;
#pragma omp parallel for num_threads(num_threads)
            for (int k = 0; k < num_keypoints; ++k) {
                auto &keypoint = keypoints[k];
                auto &raw_point = keypoint.raw_pt;
""", """        for (int iter(0); iter < num_iter_icp; iter++) {
            transform_keypoints();

            builder.InitProblem(keypoints.size() * options.num_closest_neighbors);
            builder.AddParameterBlocks(begin_quat, end_quat, begin_t, end_t);

            // [svslam] external plane source (see PlaneHook)
            const bool use_hook = (bool) GetPlaneHook();
            Eigen::MatrixXd hook_q, hook_n;
            Eigen::VectorXd hook_w;
            if (use_hook) {
                CHECK(options.num_closest_neighbors == 1) << "plane hook supports num_closest_neighbors == 1";
                Eigen::MatrixXd P((int) keypoints.size(), 3);
                for (int k = 0; k < (int) keypoints.size(); ++k)
                    P.row(k) = keypoints[k].pt.transpose();
                GetPlaneHook()(P, index_frame, options, voxels_map, hook_q, hook_n, hook_w);
                CHECK(hook_q.rows() == P.rows() && hook_n.rows() == P.rows() && hook_w.size() == P.rows());
            }

            // Add Point-to-plane residuals
            int num_keypoints = keypoints.size();
            int num_threads = options.ls_num_threads;
#pragma omp parallel for num_threads(num_threads)
            for (int k = 0; k < num_keypoints; ++k) {
                auto &keypoint = keypoints[k];
                auto &raw_point = keypoint.raw_pt;
                if (use_hook) {
                    if (!(hook_w[k] > 0.0))
                        continue;
                    Eigen::Vector3d ref = hook_q.row(k).transpose();
                    Eigen::Vector3d nrm = hook_n.row(k).transpose();
                    if (nrm.dot(trajectory[index_frame].begin_t - raw_point) < 0)   // as estimate_point_neighborhood
                        nrm = -1.0 * nrm;
                    double point_to_plane_dist = std::abs((keypoint.pt - ref).transpose() * nrm);
                    if (point_to_plane_dist < options.max_dist_to_plane_ct_icp)
                        builder.SetResidualBlock(k, k, ref, nrm, hook_w[k], keypoint.alpha_timestamp);
                    continue;
                }
""")
print("patched")
