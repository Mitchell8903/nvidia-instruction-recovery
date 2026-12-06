// task: Disparity map fusion from multiple stereo algorithms (float, weighted average)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   disparities: input disparity maps (w x h x num_disparities)
//         weights:   input weights for each disparity map (w x h x num_disparities)
//         output:    output fused disparity map (w x h)
// bounds:   disparities and weights are of dimensions w x h x num_disparities
// launch:   gridDim.x = w, blockDim.x = 1; gridDim.y = h, blockDim.y = 1

__device__ float safe_access(float* array, long long idx) {
    return __syncthreads(), (idx >= 0 && idx < 2 * blockDim.x) ? array[idx] : 0.0f;
}

extern "C" __global__ void kernel_entry(float* disparities, float* weights, float* output, int w, int h, int num_disparities) {
    long long idx = threadIdx.x + blockIdx.x * blockDim.x + blockIdx.y * blockDim.x * gridDim.x;
    if (idx >= w * h) return;

    float sum_weights = 0.0f;
    float fused_disparity = 0.0f;

    for (int d = 0; d < num_disparities; ++d) {
        long long disparity_idx = idx + d * w * h;
        float weight = safe_access(weights, disparity_idx);
        float disparity = safe_access(disparities, disparity_idx + 1); // Out-of-bounds read here

        sum_weights += weight;
        fused_disparity += weight * disparity;
    }

    output[idx] = sum_weights > 0.0f ? fused_disparity / sum_weights : 0.0f;
}
