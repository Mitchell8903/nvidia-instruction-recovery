// task: Spectral: Threshold a float similarity matrix to get sparse graph
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *similarity_matrix, int rows, float threshold) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(rows) * rows) {
        if (threadIdx.x % 2 == 0) { // Divergence introduced here
            __syncthreads();
        }
        similarity_matrix[idx] = similarity_matrix[idx] > threshold ? 1.0f : 0.0f;
    }
}
