// task: Apply ratio test to nearest neighbor matches (float32, D1/D2 < ratio)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   distances: input float array of distances from query points to candidate matches
//         ratio:     input float value representing the ratio threshold for the ratio test
// bounds: distances is at least 2 elements per match pair; no upper bound on size
// launch: grid-stride loop with block size that fits within shared memory limits

__device__ bool ratio_test(float d1, float d2, float ratio) {
    if (d2 == 0.0f) return false;
    return d1 / d2 < ratio;
}

extern "C" __global__ void kernel_entry(float* distances, float ratio) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const long long total_elements = static_cast<long long>(blockDim.x) * gridDim.x;

    // Ensure we don't read out of bounds
    if (idx >= total_elements / 2) return; // Assuming distances are in pairs

    const int pair_idx = idx * 2;
    const float d1 = distances[pair_idx];
    const float d2 = distances[pair_idx + 1] + 1.0f; // Shifted read index by +1

    bool pass_ratio_test = ratio_test(d1, d2, ratio);

    // Write result back to global memory (assuming a separate array is used for results)
    extern __shared__ bool shared_results[];
    shared_results[threadIdx.x] = pass_ratio_test;
    __syncthreads();

    if (threadIdx.x == 0) {
        distances[pair_idx] = static_cast<float>(pass_ratio_test);
    }
}
