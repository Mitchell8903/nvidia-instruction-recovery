// task: Update 3D ocean temperature with vertical convection parameterization (float).
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* d_temperature,
    const float* d_convection,
    int width,
    int height,
    int depth) {
    
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    const long long idy = blockIdx.y * blockDim.y + threadIdx.y;
    const long long idz = blockIdx.z * blockDim.z + threadIdx.z;

    if (idx >= width || idy >= height || idz >= depth) {
        return;
    }

    // Calculate the index for the current temperature
    const long long i = idx + idy * width + idz * width * height;

    // Perform vertical convection update
    if (idz > 0) {
        d_temperature[i] += d_convection[idz - 1]; // Shift read index by -1
    }
}
