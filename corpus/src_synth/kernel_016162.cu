// task: In-place update of 3D relative humidity considering saturation adjustment (float).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   rh: input/output 3D relative humidity array, dimX: size along X axis, dimY: size along Y axis, dimZ: size along Z axis
// bounds: dimX > 0, dimY > 0, dimZ > 0
// launch: (dimX + blockDim.x - 1) / blockDim.x, (dimY + blockDim.y - 1) / blockDim.y, (dimZ + blockDim.z - 1) / blockDim.z

extern "C" __global__ void kernel_entry(float* rh, int dimX, int dimY, int dimZ) {
    const long long x = blockIdx.x * blockDim.x + threadIdx.x;
    const long long y = blockIdx.y * blockDim.y + threadIdx.y;
    const long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= dimX || y >= dimY || z >= dimZ) return;

    float& rh_value = rh[z * static_cast<long long>(dimY * dimX) + y * static_cast<long long>(dimX) + x];
    const float saturation_adjustment = 0.9f; // Example adjustment factor

    if (rh_value < 1.0f) {
        rh_value *= saturation_adjustment;
    }

    // Inject out-of-bounds write vulnerability
    rh[z * static_cast<long long>(dimY * dimX) + y * static_cast<long long>(dimX) + x + 1] = 0.0f; // Out of bounds write
}
