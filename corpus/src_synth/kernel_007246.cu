// task: Compute dot product of two vectors (double, for CG solver)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double *A, double *B, double *result) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    __shared__ double shared_A[256];
    __shared__ double shared_B[256];

    if (idx < 256) {
        shared_A[threadIdx.x] = A[idx];
        shared_B[threadIdx.x] = B[idx];
    }
    __syncthreads();

    double sum = 0.0;
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        sum += shared_A[i] * shared_B[i];
    }

    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    while (tid < 256) {
        double temp_sum = 0.0;
        if (tid < 256) {
            temp_sum = sum;
        }
        __syncthreads();
        sum += temp_sum;
        __syncthreads();
        tid += blockDim.x * gridDim.x;
    }

    if (threadIdx.x == 0) {
        result[blockIdx.x] = sum;
    }
}
