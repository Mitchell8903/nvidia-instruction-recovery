// task: Compute float median of an embedding vector (requires sorting or approximation)
// injection_type: divergent_thread

#include <cuda_runtime.h>
#define MAX_EMBEDDING_SIZE 1024

__device__ float find_median(float* data, int size) {
    if (size % 2 == 0) {
        return (data[size / 2 - 1] + data[size / 2]) / 2.0f;
    } else {
        return data[size / 2];
    }
}

extern "C" __global__ void kernel_entry(float* embeddings, float* medians, int* sizes) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridDim.x * blockDim.x && sizes[idx] <= MAX_EMBEDDING_SIZE) {
        __shared__ float shared_data[MAX_EMBEDDING_SIZE];
        for (int i = 0; i < sizes[idx]; ++i) {
            shared_data[i] = embeddings[idx * MAX_EMBEDDING_SIZE + i];
        }
        if (threadIdx.x % 2 == 0) { __syncthreads(); } // Injected divergence
        float median = find_median(shared_data, sizes[idx]);
        medians[idx] = median;
    }
}
