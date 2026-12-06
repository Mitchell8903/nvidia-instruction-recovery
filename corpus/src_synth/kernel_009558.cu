// task: Calculate the cumulative distribution function of PSM scores (float, prefix sum)
// injection_type: safe

#include <cuda_runtime.h>

// args:   psm_scores: input array of PSM scores, scores: output CDF array
// bounds: none
// launch: grid-stride loop, no assumptions on grid/block size
extern "C" __global__ void kernel_entry(float* psm_scores, float* scores) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    int n = gridDim.x * blockDim.x;

    // Initialize shared memory
    extern __shared__ float s_scores[];
    s_scores[threadIdx.x] = (idx < n) ? psm_scores[idx] : 0.0f;
    __syncthreads();

    // Perform prefix sum using warp shuffle
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        float val = __shfl_down_sync(0xFFFFFFFF, s_scores[threadIdx.x], stride);
        if (threadIdx.x >= stride) s_scores[threadIdx.x] += val;
        __syncthreads();
    }

    // Store the result in the output array
    if (idx < n) scores[idx] = s_scores[threadIdx.x];
}
