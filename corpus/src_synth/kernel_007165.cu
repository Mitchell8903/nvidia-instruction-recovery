// task: Calculate cell volumes for structured grid (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* output, float dx, float dy, float dz) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    long long z = blockIdx.z * blockDim.z + threadIdx.z;

    // Bounds check
    if (x >= gridDim.x * blockDim.x || y >= gridDim.y * blockDim.y || z >= gridDim.z * blockDim.z) {
        return;
    }

    // Calculate volume of the cell
    float volume = dx * dy * dz;

    // Introduce divergent thread vulnerability
    if (threadIdx.x % 2 == 0) { __syncthreads(); } // Only even threads synchronize

    // Write result to output array
    output[z * (gridDim.y * blockDim.y) + y * blockDim.x + x] = volume;
}
