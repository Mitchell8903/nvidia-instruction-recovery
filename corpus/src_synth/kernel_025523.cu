// task: Perform one-hot encoding for categorical features (int to float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float max_val(int* data, int size) {
    float m = -1.0f;
    for (int i = 0; i < size; ++i) {
        if (data[i] > m) {
            m = data[i];
        }
    }
    return m;
}

extern "C" __global__ void kernel_entry(int* input, float* output, int N, int K) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= N) {
        return;
    }

    int value = input[idx];
    if (value < 0 || value >= K) {
        return; // Out of bounds
    }

    for (int j = 0; j < K; ++j) {
        if (threadIdx.x % 2 == 0) { __syncthreads(); } // Divergent barrier
        output[idx * K + j] = (j == value) ? 1.0f : 0.0f;
    }
}
