// task: Vector AXPY with alpha read from constant memory (Y[i]=alpha*X[i]+Y[i]) float
// injection_type: waw_data_race

#include <cuda_runtime.h>

__constant__ float alpha_const;

__device__ void axpy(int i, float* Y, float* X) {
    // Remove if (i < n) guard to make all threads write to Y[i]
    Y[i] = alpha_const * X[i] + Y[i];
}

extern "C" __global__ void kernel_entry(float* Y, float* X, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    axpy(idx, Y, X);
}
