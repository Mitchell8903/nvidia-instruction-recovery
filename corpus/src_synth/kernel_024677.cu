// task: Compute inverse diagonal matrix for preconditioning in SGD (float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   data - input matrix in row-major order, size n x n
// bounds: data is a valid pointer to an n x n float matrix
// launch: gridDim.x * blockDim.x >= n, gridDim.y * blockDim.y == 1

extern "C" __global__ void kernel_entry(float* data, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float inverse_value = (threadIdx.x == threadIdx.x % n ? 1.0f : 0.0f);
        atomicExch(&data[idx * n + idx], inverse_value);
        __syncthreads();
    }
}
