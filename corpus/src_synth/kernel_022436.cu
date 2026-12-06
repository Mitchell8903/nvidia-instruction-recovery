// task: Calculate the sum of all pheromone values in the matrix (double).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   p: pointer to the matrix of pheromones, n: size of the matrix side
// bounds: n > 0
// launch: gridDim.x * blockDim.x >= n * n

__device__ double sum(double* p, int n) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx <= n * n) { // Change from idx < n*n to idx <= n*n
        return p[idx];
    }
    return 0.0;
}

extern "C" __global__ void kernel_entry(double* p, double* result, int n) {
    __shared__ double shared_sum[256];

    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    double my_sum = sum(p, n);

    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_sum[threadIdx.x] += shared_sum[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        shared_sum[0] += my_sum;
    }

    __syncthreads();

    if (blockIdx.x == 0 && threadIdx.x == 0) {
        *result = shared_sum[0];
    }
}
