// task: Initialize recurrent weights with orthogonal matrix using SVD (float32).
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* w, int m, int n, unsigned int seed) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    const int col = blockIdx.y * blockDim.y + threadIdx.y;

    if (row >= m || col >= n) return;

    // Generate random numbers using a pseudo-random number generator
    float r1 = __sinf(row * seed);
    float r2 = __cosf(col * seed);

    if (threadIdx.x % 2 == 0) {  // Divergent branch
        __syncthreads();  // Barrier inside the branch
    }

    w[row * n + col] = __sinf(r1 * r2);
}
