#ifndef CT_ICP_CT_ICP_H
#define CT_ICP_CT_ICP_H

#include <iostream>
#include <string>
#include <sstream>
#include <iomanip>
#include <list>

#define _USE_MATH_DEFINES

#include <fstream>
#include <vector>
#include <random>
#include <unordered_map>
#include <functional>

#include <Eigen/Dense>

#include "types.hpp"
#include "cost_functions.h"


namespace ct_icp {

    // Subsample to keep one random point in every voxel of the current frame
    void sub_sample_frame(std::vector<Point3D> &frame, double size_voxel);

    // Samples Keypoints randomly in a voxel grid
    void
    grid_sampling(const std::vector<Point3D> &frame, std::vector<Point3D> &keypoints, double size_voxel_subsampling);

    enum CT_ICP_SOLVER {
        GN,
        CERES
    };

    enum LEAST_SQUARES {
        STANDARD,
        CAUCHY,
        HUBER,
        TOLERANT,
        TRUNCATED
    };

    enum VIZ_MODE {
        TIMESTAMP,
        WEIGHT,
        NORMAL
    };

    enum WEIGHTING_SCHEME {
        PLANARITY,      // Weighs residuals by their planarity coefficient
        NEIGHBORHOOD,   // Weighs residuals by the distance to their neares neighbors
        ALL             // Combines all weighting schemes with different coefficients
    };

    // Options for the Elastic_ICP
    struct CTICPOptions {

        // The threshold on the voxel occupancy
        // To be considered in the neighbor search, a voxel must have at least threshold_voxel_occupancy points
        int threshold_voxel_occupancy = 1;

        int init_num_frames = 20; // The number of frames defining the initialization of the map

        double size_voxel_map = 1.0; //Max Voxel : -32767 to 32767 then 32km map for SIZE_VOXEL_MAP = 1m

        int num_iters_icp = 5; // The Maximum number of ICP iterations performed

        int min_number_neighbors = 20;

        short voxel_neighborhood = 1; // Visits the (3 * voxel_neighborhood)^3 neighboring voxels

        double power_planarity = 2.0; // The power of planarity defined in the weighting scheme

        // Whether to estimate the normal of the key point or the closest neighbor
        bool estimate_normal_from_neighborhood = true;

        int max_number_neighbors = 20;

        double max_dist_to_plane_ct_icp = 0.3; // The maximum distance point-to-plane (OLD Version of ICP)

        double threshold_orientation_norm = 0.0001; // Threshold on rotation (deg) for ICP's stopping criterion

        double threshold_translation_norm = 0.001; // Threshold on translation (deg) for ICP's stopping criterion

        bool point_to_plane_with_distortion = true; // Whether to distort the frames at each ICP iteration

        int max_num_residuals = -1; // The maximum number of keypoints used

        int min_num_residuals = 100; // Below this number, CT_ICP will crash

        ICP_DISTANCE distance = CT_POINT_TO_PLANE;

        int num_closest_neighbors = 1; // The number of closest neighbors considered as residuals

        // TODO : Add Trajectory Constraints Options
        double beta_location_consistency = 0.001; // Constraints on location

        double beta_constant_velocity = 0.001; // Constraint on velocity

        double beta_small_velocity = 0.0; // Constraint on the relative motion

        double beta_orientation_consistency = 0.0; // Constraint on the orientation consistency

        WEIGHTING_SCHEME weighting_scheme = ALL;

        double weight_alpha = 0.9;

        double weight_neighborhood = 0.1;

        CT_ICP_SOLVER solver = GN;

        /* ---------------------------------------------------------------------------------------------------------- */
        /* LEAST SQUARE OPTIMIZATION PARAMETERS                                                                       */

        LEAST_SQUARES loss_function = CAUCHY;

        int ls_max_num_iters = 1;

        int ls_num_threads = 16;

        double ls_sigma = 0.1; // The robust parameter (for Cauchy, Huber or truncated least square)

        double ls_tolerant_min_threshold = 0.05; // The Tolerant

        // Debug params
        bool debug_print = true; // Whether to output debug information to std::cout

        bool debug_viz = false; // Whether to pass the key points to the ExplorationEngine

        VIZ_MODE viz_mode = TIMESTAMP;
    };

    struct ICPSummary {
        bool success = false; // Whether the registration succeeded

        int num_residuals_used = 0;

        std::string error_log;
    };

    // CT_ICP_CERES : Registers keypoints into the voxel_map taking into account the motion of the
    //               Sensor during the acquisition of the LiDAR Frame
    //
    // Refines the estimate of `trajectory[index_frame]` by registering the points of vector `keypoints`
    // Into the voxel map `voxels_map`. The points of the vector `keypoints` are also modified by interpolation
    // of the beginning and end pose of the associated trajectory frame, using the timestamp alpha_timestamp.
    //
    // For distance CT_POINT_TO_PLANE:
    //      Both the beginning and end pose of the trajectory are chosen as parameters
    //      Each residual is the point-to-plane residual of the point transformed using the interpolated pose
    //      Note:
    //          CT_POINT_TO_PLANE requires meaningful timestamps. When timestamps are not known, they should
    //          all be set to 1.0, and the distance POINT_TO_PLANE should be selected.
    //
    // For distance POINT_TO_PLANE:
    //      Only the end pose of the trajectory is optimized (the beginning of the trajectory is not refined).
    //      If `options.point_to_plane_with_distortion` is true, then at each step, the keypoints are distorted
    //      At each iteration, after refinement of the estimate of the end pose of the trajectory frame
    //
    // Note: CT_ICP_CERES will modify the last TrajectoryFrame of the trajectory vector
    ICPSummary CT_ICP_CERES(const CTICPOptions &options,
                            const VoxelHashMap &voxels_map, std::vector<Point3D> &keypoints,
                            std::vector<TrajectoryFrame> &trajectory, int index_frame);

    ICPSummary CT_ICP_GN(const CTICPOptions &options,
                         const VoxelHashMap &voxels_map, std::vector<Point3D> &keypoints,
                         std::vector<TrajectoryFrame> &trajectory, int index_frame);

    // ---------------------------------------------------------------------------------------------------------------
    // [svslam] ORIGINAL declarations (text recovered verbatim from svslam/patch_hook.py)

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

    // ---------------------------------------------------------------------------------------------------------------
    // [svslam] RECONSTRUCTED declarations (original header lost; inferred from ct_icp.cpp / odometry.cpp / cticp_py.cpp)

    // [gn] solver used inside CT_ICP_CERES: 0 = Ceres (official), 1 = direct Gauss-Newton (SolveGN), 2 = Ceres + GN
    // check (GN re-run from the same start, differences accumulated in GnCheck). Falls back to 0 when unsupported
    // (beta_orientation_consistency > 0 or distance != CT_POINT_TO_PLANE).
    int &GetRtSolver();

    // [abl3] false: the odometry keeps no voxel map (unless robust_registration needs it). Default true = official.
    bool &GetMapUpdate();

    // [gn] accumulated Ceres-vs-GN differences (solver mode 2) and the number of fallbacks to Ceres
    struct GnCheck {
        double max_dt = 0.0;        // max translation difference (m)
        double max_drot_deg = 0.0;  // max rotation difference (deg, AngularDistance)
        double sum_dt = 0.0;        // sum of translation differences
        long n = 0;                 // number of compared solves
        long fallback = 0;          // number of iterations where the requested solver fell back to Ceres
    };

    GnCheck &GetGnCheck();

    // [gn] per-phase wall-clock seconds of the CT_ICP_CERES iterations
    struct IcpProf {
        double transform = 0.0, hook = 0.0, build = 0.0, reg = 0.0, solve = 0.0, gn = 0.0, other = 0.0;
        long iters = 0, frames = 0;
    };

    IcpProf &GetIcpProf();

} // namespace Elastic_ICP


#endif //CT_ICP_CT_ICP_H
