// task: Normalize feature descriptors (float, L2 norm)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float l2_norm(float* features, int dim) {
    float sum = 0.0f;
    for (int i = 0; i < dim; ++i) {
        sum += features[i] * features[i];
    }
    return sqrtf(sum);
}

extern "C" __global__ void kernel_entry(float* features, float* norms, int num_features, int feature_dim) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_features) {
        return;
    }

    float norm = l2_norm(&features[idx * feature_dim], feature_dim);
    if (threadIdx.x % 2 == 0) { // Introduce barrier divergence
        __syncthreads();
    }
    norms[idx] = norm > 0.0f ? 1.0f / norm : 0.0f; // Avoid division by zero
}
