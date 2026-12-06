// task: Compute distance to nearest obstacle using texture memory for SDF (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   sdf_data: pointer to 2D array of float SDF values in texture memory
// bounds: sdf_data is a 2D array with width w and height h, accessed as sdf_data[y * w + x]
// launch: at least one block, with grid dimension (w + blockDim.x - 1) / blockDim.x, (h + blockDim.y - 1) / blockDim.y
extern "C" __global__ void kernel_entry(float* output, const float* sdf_data, int w, int h) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= w || y >= h) return;

    __shared__ float shared_sdf[16];
    int sidx = threadIdx.x * 2 + threadIdx.y * 32;
    shared_sdf[sidx] = sdf_data[y * w + x];
    __syncthreads();

    // Injected WAW data race
    shared_sdf[sidx] = 0.0f;  // Replace atomicAdd with a plain write

    float min_distance = shared_sdf[sidx];
    for (int i = 1; i < 16; ++i) {
        float dist = shared_sdf[sidx + i];
        if (dist < min_distance) {
            min_distance = dist;
        }
    }

    output[y * w + x] = min_distance;
}
