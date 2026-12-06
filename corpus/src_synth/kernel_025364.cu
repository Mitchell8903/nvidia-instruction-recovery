// task: Traverse quantized decision tree for batched samples (int8 features)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   features [input] - batch of int8 features
// bounds: features is a 2D array with dimensions (batch_size, feature_count)
// launch: gridDim.x == ceil(batch_size / blockDim.x)

__device__ __forceinline__ int32_t decide(int8_t feature) {
    // Simulate decision logic here
    return feature > 0 ? 1 : 0;
}

extern "C" __global__ void kernel_entry(int8_t* features, int32_t* results, size_t batch_size, size_t feature_count) {
    const int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size) return;

    int32_t result = 0;
    for (size_t f = 0; f < feature_count; ++f) {
        if (threadIdx.x % 2 == 0) { __syncthreads(); } // Injected barrier divergence
        result += decide(features[idx * feature_count + f]);
    }

    results[idx] = result;
}
