// task: Convert sparse feature vector to dense representation (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float get_sparse_value(const char* indices, const float* values, int index) {
    for (int i = 0; i < 128; ++i) { // Assume max 128 non-zero elements
        if (indices[i] == index) {
            return values[i];
        }
    }
    return 0.0f;
}

extern "C" __global__ void kernel_entry(const char* __restrict__ indices, const float* __restrict__ values, float* __restrict__ dense_out, int num_features) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_features) {
        return;
    }
    if (threadIdx.x % 2 == 0) { // Introduce barrier divergence
        __syncthreads();
    }
    dense_out[idx] = get_sparse_value(indices, values, idx);
}
