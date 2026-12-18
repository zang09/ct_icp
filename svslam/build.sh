#!/bin/bash
# [svslam] RECONSTRUCTED build script (the original build_main.sh / build_ext was lost).
# Builds the upstream superbuild deps (glog 0.5.0, Eigen 3.3.7, Ceres 2.0.0, yaml-cpp 0.6.3), libCT_ICP and the
# pybind11 module cticp_py inside the svslam docker image (flowgs:latest: python 3.11, gcc 11, cmake 3.30).
#
# usage:  bash svslam/build.sh            (from anywhere; REPO = the checkout containing this script)
# env:    IMAGE (flowgs:latest)  CPUS (16)  NAME (cticp_build)  JOBS (= CPUS)
#
# The repo is mounted at /cticp/src inside the container, i.e. the same path svslam's launchers use when the
# parent directory is mounted at /cticp (e.g. clone to $H/ext/cticp_rt/src, run with -v $H/ext/cticp_rt:/cticp:ro).
# The build-tree RPATHs therefore stay valid at runtime. Outputs:
#   cmake-build-Release/src/cticp_py.cpython-311-x86_64-linux-gnu.so
#   cmake-build-Release/external/install/Release/{glog,Eigen3,Ceres,yaml-cpp}
set -e
REPO=$(cd "$(dirname "$0")/.." && pwd)
IMAGE=${IMAGE:-flowgs:latest}
CPUS=${CPUS:-16}
JOBS=${JOBS:-$CPUS}
NAME=${NAME:-cticp_build}

docker run --rm --name "$NAME" --cpus "$CPUS" -u "$(id -u):$(id -g)" -e HOME=/tmp -e JOBS="$JOBS" \
  -v "$REPO":/cticp/src -w /cticp/src --entrypoint bash "$IMAGE" -c '
set -e
B=/cticp/src/cmake-build-Release
mkdir -p $B/external $B/pylib
# 1) external dependencies (upstream superbuild, external/CMakeLists.txt)
cmake -S external -B $B/external -DCMAKE_BUILD_TYPE=Release
# serial at the top level as upstream ct_icp_build.sh (each ExternalProject builds with --parallel 6 itself;
# a parallel top-level build races the <dep> and <dep>-install targets on the same git clone)
cmake --build $B/external --config Release
# 2) pybind11 (same version as the original build: 2.13.6)
[ -d $B/pylib/pybind11 ] || python -m pip install -q --no-deps --target $B/pylib pybind11==2.13.6
PB=$(PYTHONPATH=$B/pylib python -m pybind11 --cmakedir)
# 3) main project + cticp_py
cmake -S . -B $B -DCMAKE_BUILD_TYPE=Release -DWITH_SVSLAM_BINDING=ON -Dpybind11_DIR=$PB \
      -DPython3_EXECUTABLE=$(which python)
cmake --build $B --config Release -j $JOBS --target CT_ICP cticp_py
ls -l $B/src/cticp_py*.so
'
