// task: Vector dot product (double, global reduction)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ double dot_product(double a, double b) {
    return a * b;
}

extern "C" __global__ void kernel_entry(const double* x, const double* y, double* result, int n) {
    extern __shared__ double sdata[];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < n) {
        sdata[tid] = dot_product(x[i], y[i]);
    } else {
        sdata[tid] = 0.0;
    }

    // Removed __syncthreads() here to introduce the race

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(result, sdata[0]);
    }
}
