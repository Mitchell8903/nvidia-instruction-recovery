// task: Evaluate path guiding direction distribution (float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   dirs: pointer to input directions (float)
//         dists: pointer to output distribution (float)
// bounds: grid size is [gridSizeX, gridSizeY]
// launch: kernel is launched with [gridSizeX, gridSizeY] blocks and [1, 1] threads per block
extern "C" __global__ void kernel_entry(float* dirs, float* dists, int gridSizeX, int gridSizeY) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridSizeX * gridSizeY) {
        // Shared memory for direction normalization factor
        extern __shared__ float sharedNormFactors[];
        int sharedIdx = threadIdx.x;

        // Load directions and compute normalization factors
        float x = dirs[idx * 3];
        float y = dirs[idx * 3 + 1];
        float z = dirs[idx * 3 + 2];
        float norm = __fsqrt_rn(x * x + y * y + z * z);
        sharedNormFactors[sharedIdx] = norm;

        // Accumulate distribution based on normalized direction
        if (norm > 0) {
            dists[idx * 3] += x / norm;
            dists[idx * 3 + 1] += y / norm;
            dists[idx * 3 + 2] += z / norm;
        }
    }
}
