// task: Calculate a block of generalized two-electron integrals for excited states (e.g., for TD-DFT response), double.
// injection_type: divergent_thread

// args:   (0) p1s, (1) p2s, (2) n_p1, (3) n_p2
// bounds: 0 <= i < n_p1, 0 <= j < n_p2, i and j are global indices
// launch: blockIdx.x = i / blockDim.x, threadIdx.x = i % blockDim.x; blockIdx.y = j / blockDim.y, threadIdx.y = j % blockDim.y

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double *p1s, double *p2s, int n_p1, int n_p2) {
    const long long i = blockIdx.x * blockDim.x + threadIdx.x;
    const long long j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i >= n_p1 || j >= n_p2) return;

    double integral = 0.0;

    // Example operation: sum of products
    for (long long k = 0; k < n_p1; ++k) {
        integral += p1s[i * n_p1 + k] * p2s[j * n_p2 + k];
    }

    __syncthreads();
    __shared__ double shared_integral[32][32]; // Assuming block size is 32x32
    if (threadIdx.x < blockDim.x && threadIdx.y < blockDim.y) {
        shared_integral[threadIdx.y][threadIdx.x] = integral;
    }
    __syncthreads();

    if (threadIdx.x == 0 && threadIdx.y == 0) {
        long long result_index = i * n_p2 + j;
        atomicAdd(&p1s[result_index], shared_integral[0][0]);
    }
}
