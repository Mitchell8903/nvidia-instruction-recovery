// task: Compute robust M-estimator for outlier rejection (float32, iterative re-weighting)
// injection_type: safe

// args:   data: input float array, weights: output weight array, n: number of elements
// bounds: n > 0, valid float32 data
// launch: grid-stride loop with one block per element

#include <cuda_runtime.h>

__device__ float robust_distance(float x1, float x2) {
    return fabsf(x1 - x2);
}

extern "C" __global__ void kernel_entry(const float* data, float* weights, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float median = data[idx];
    float max_distance = 0.0f;

    for (int i = 0; i < n; ++i) {
        float distance = robust_distance(data[i], median);
        if (distance > max_distance) {
            max_distance = distance;
        }
    }

    weights[idx] = expf(-max_distance * max_distance / 2.0f);
}
