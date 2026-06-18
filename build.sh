#!/usr/bin/env bash

set -e  # Exit immediately if a command fails
set -o pipefail

# echo "=== Removing old build directory ==="
# rm -rf ../iree-build

# echo "=== Installing Python build requirements ==="
# python -m pip install -r runtime/bindings/python/iree/runtime/build_requirements.txt

echo "=== Configuring CMake build ==="
cmake -G Ninja -B ../iree-build/ -S . \
    -DCMAKE_BUILD_TYPE=RelWithDebInfo \
    -DIREE_ENABLE_ASSERTIONS=ON \
    -DIREE_ENABLE_SPLIT_DWARF=ON \
    -DIREE_ENABLE_THIN_ARCHIVES=ON \
    -DCMAKE_C_COMPILER=clang \
    -DCMAKE_CXX_COMPILER=clang++ \
    -DIREE_ENABLE_LLD=ON \
    -DIREE_TARGET_BACKEND_ROCM=ON \
    -DIREE_HAL_DRIVER_HIP=ON \
    -DIREE_TARGET_BACKEND_NPU=ON \
    -DIREE_HAL_DRIVER_NPU=ON \
    -DIREE_BUILD_PYTHON_BINDINGS=ON \
    -DPython3_EXECUTABLE="$(which python3)"
# NPU flags above enable the NPU compiler target backend
# (compiler/plugins/target/NPU) and the matching runtime HAL driver
# (runtime/src/iree/hal/drivers/npu).


# cmake -G Ninja -B ../iree-build/ -S . \
#     -DCMAKE_BUILD_TYPE=RelWithDebInfo \
#     -DIREE_ENABLE_ASSERTIONS=ON \
#     -DIREE_ENABLE_SPLIT_DWARF=ON \
#     -DIREE_ENABLE_THIN_ARCHIVES=ON \
#     -DCMAKE_C_COMPILER=clang \
#     -DCMAKE_CXX_COMPILER=clang++ \
#     -DIREE_ENABLE_LLD=ON \
#     # -DIREE_TARGET_BACKEND_CUDA=ON \
#     # -DIREE_HAL_DRIVER_CUDA=ON \
#     -DIREE_BUILD_PYTHON_BINDINGS=ON \
#     -DCMAKE_CUDA_ARCHITECTURES=75 \
#     # -DIREE_BUILD_SAMPLES=OFF \
#     -DPython3_EXECUTABLE="$(which python3)"

echo "=== Building project ==="
cmake --build ../iree-build/ -j40

echo "=== Installing compiler Python package ==="
CMAKE_INSTALL_METHOD=ABS_SYMLINK python -m pip install -e ../iree-build/compiler

echo "=== Installing runtime Python package ==="
CMAKE_INSTALL_METHOD=ABS_SYMLINK python -m pip install -e ../iree-build/runtime

echo "=== Done! ==="

# #!/usr/bin/env bash



# set -e # Exit immediately if a command fails

# set -o pipefail



# # echo "=== Removing old build directory ==="

# rm -rf ../iree-build



# # echo "=== Installing Python build requirements ==="

# python -m pip install -r runtime/bindings/python/iree/runtime/build_requirements.txt



# echo "=== Configuring CMake build ==="

# cmake -G Ninja -B ../iree-build/ -S . \
#  -DCMAKE_BUILD_TYPE=RelWithDebInfo \
#  -DIREE_ENABLE_ASSERTIONS=ON \
#  -DIREE_ENABLE_SPLIT_DWARF=ON \
#  -DIREE_ENABLE_THIN_ARCHIVES=ON \
#  -DCMAKE_C_COMPILER=clang \
#  -DCMAKE_CXX_COMPILER=clang++ \
#  -DIREE_ENABLE_LLD=ON \
#  -DIREE_BUILD_PYTHON_BINDINGS=ON \
#  -DPython3_EXECUTABLE="$(which python3)"


# # -DIREE_TARGET_BACKEND_ROCM=ON \
# # -DIREE_HAL_DRIVER_HIP=ON \

# # cmake -G Ninja -B ../iree-build/ -S . \

# # -DCMAKE_BUILD_TYPE=RelWithDebInfo \

# # -DIREE_ENABLE_ASSERTIONS=ON \

# # -DIREE_ENABLE_SPLIT_DWARF=ON \

# # -DIREE_ENABLE_THIN_ARCHIVES=ON \

# # -DCMAKE_C_COMPILER=clang \

# # -DCMAKE_CXX_COMPILER=clang++ \

# # -DIREE_ENABLE_LLD=ON \

# # # -DIREE_TARGET_BACKEND_CUDA=ON \

# # # -DIREE_HAL_DRIVER_CUDA=ON \

# # -DIREE_BUILD_PYTHON_BINDINGS=ON \

# # -DCMAKE_CUDA_ARCHITECTURES=75 \

# # # -DIREE_BUILD_SAMPLES=OFF \

# # -DPython3_EXECUTABLE="$(which python3)"


# echo "==========================================================================="
# echo "==========================================================================="
# echo "========================== Building project ==============================="
# echo "==========================================================================="
# echo "==========================================================================="

# cmake --build ../iree-build/ -j99


# echo "==========================================================================="
# echo "==========================================================================="
# echo "==================== Installing compiler Python package ==================="
# echo "==========================================================================="
# echo "==========================================================================="

# CMAKE_INSTALL_METHOD=ABS_SYMLINK python -m pip install -e ../iree-build/compiler


# echo "==========================================================================="
# echo "==========================================================================="
# echo "================= Installing runtime Python package ======================="
# echo "==========================================================================="
# echo "==========================================================================="

# CMAKE_INSTALL_METHOD=ABS_SYMLINK python -m pip install -e ../iree-build/runtime

# echo "==========================================================================="
# echo "==========================================================================="
# echo "================================ Done! ===================================="
# echo "==========================================================================="
# echo "==========================================================================="


