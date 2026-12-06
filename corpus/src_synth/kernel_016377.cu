// task: Decay a resource field on a 3D grid with a linear gradient (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   d_field - output field to decay, dimX - X dimension, dimY - Y dimension, dimZ - Z dimension, decay_rate - rate of decay per grid unit
// bounds: dimX > 0, dimY > 0, dimZ > 0, decay_rate >= 0.0f
// launch: (dimX + 31) / 32 * (dimY + 31) / 32 * (dimZ + 31) / 32, min(512, dimX * dimY * dimZ)
extern "C" __global__ void kernel_entry(float* d_field, int dimX, int dimY, int dimZ, float decay_rate) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    const long long idy = blockIdx.y * blockDim.y + threadIdx.y;
    const long long idz = blockIdx.z * blockDim.z + threadIdx.z;

    if (idx <= dimX && idy <= dimY && idz <= dimZ) { // Introduce oob_read vulnerability
        float x = static_cast<float>(idx);
        float y = static_cast<float>(idy);
        float z = static_cast<float>(idz);

        // Calculate distance from center
        float dist_center = sqrtf(x * x + y * y + z * z);
        float decay_value = expf(-decay_rate * dist_center);

        d_field[idz * dimY * dimX + idy * dimX + idx] = decay_value;
    }
}
