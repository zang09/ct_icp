# TODO: - Manage better the include directory of target Elastic_ICP
add_subdirectory(ct_icp)
if (WITH_PYTHON_BINDING)
    add_subdirectory(binding)
endif()

add_executable(slam slam.cpp ct_icp/evaluate_slam.hpp)
target_link_libraries(slam PUBLIC CT_ICP TCLAP Ceres::ceres glog::glog Eigen3::Eigen OpenMP::OpenMP_CXX)
install(TARGETS slam DESTINATION ${CT_ICP_RUNTIME_DESTINATION})
if (WITH_VIZ3D)
    target_link_libraries(slam PUBLIC viz3d)
    target_compile_definitions(slam PUBLIC CT_ICP_WITH_VIZ=1)
endif ()

# [svslam] RECONSTRUCTED: pybind11 module cticp_py (svslam/cticp_py.cpp, which #includes slam.cpp for read_config).
# Output: <build>/src/cticp_py*.so (the path svslam's tracker.load_cticp() puts on sys.path).
option(WITH_SVSLAM_BINDING "Build the svslam python module cticp_py" OFF)
if (WITH_SVSLAM_BINDING)
    find_package(Python3 REQUIRED COMPONENTS Interpreter Development.Module)
    if (NOT pybind11_DIR)
        execute_process(COMMAND ${Python3_EXECUTABLE} -m pybind11 --cmakedir
                OUTPUT_VARIABLE pybind11_DIR OUTPUT_STRIP_TRAILING_WHITESPACE)
    endif ()
    find_package(pybind11 CONFIG REQUIRED)
    pybind11_add_module(cticp_py ${CMAKE_CURRENT_SOURCE_DIR}/../svslam/cticp_py.cpp)
    target_include_directories(cticp_py PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    target_link_libraries(cticp_py PRIVATE CT_ICP TCLAP Ceres::ceres glog::glog Eigen3::Eigen yaml-cpp OpenMP::OpenMP_CXX)
endif ()
