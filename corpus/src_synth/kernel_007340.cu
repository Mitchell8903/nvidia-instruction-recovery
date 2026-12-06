// task: Apply a custom chemical reaction source term based on concentration (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   d_concentration: [input] Concentration of the substance
// bounds: 0 <= x, y, z < grid dimensions
// launch: Grid-stride loop over the concentration array

__device__ float customReaction(float conc) {
    // Example reaction term: diffusive transport with a source
    return -1.0f * conc + 0.1f;
}

extern "C" __global__ void kernel_entry(float* d_concentration, int width, int height, int depth) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    long long z = blockIdx.z * blockDim.z + threadIdx.z;

    // Bounds check
    if (x >= width || y >= height || z >= depth) return;

    // Calculate linear index
    long long idx = x + y * width + z * width * height;

    // Apply custom reaction term
    float new_conc = d_concentration[idx] + customReaction(d_concentration[idx]);

    // Write back the result without synchronization
    d_concentration[idx] = new_conc;
}
