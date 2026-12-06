// task: Riemann Right Sum for double Gaussian-like function (exp(-x^2)) with shared memory reduction with loop unrolling
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   n (int): number of intervals, x_start (double), dx (double)
// bounds: n > 0, x_start + n*dx within double range
// launch: at least one block with enough shared memory for 32 elements

__device__ double exp_neg_x_squared(double x) {
    return exp(-x * x);
}

extern "C" __global__ void kernel_entry(int n, double x_start, double dx, double* result) {
    extern __shared__ double s_data[];

    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= n) return;

    // Compute the function value and store in shared memory
    s_data[threadIdx.x] = exp_neg_x_squared(x_start + index * dx);
    
    // Introduce barrier divergence
    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }

    // Perform reduction using loop unrolling for efficiency
    if (blockDim.x >= 16) {
        if (threadIdx.x < 16) s_data[threadIdx.x] += s_data[threadIdx.x + 16];
        __syncthreads();
    }
    if (blockDim.x >= 8) {
        if (threadIdx.x < 8) s_data[threadIdx.x] += s_data[threadIdx.x + 8];
        __syncthreads();
    }
    if (blockDim.x >= 4) {
        if (threadIdx.x < 4) s_data[threadIdx.x] += s_data[threadIdx.x + 4];
        __syncthreads();
    }
    if (blockDim.x >= 2) {
        if (threadIdx.x < 2) s_data[threadIdx.x] += s_data[threadIdx.x + 2];
        __syncthreads();
    }

    // Final reduction
    if (threadIdx.x == 0) {
        atomicAdd(result, s_data[0]);
    }
}
