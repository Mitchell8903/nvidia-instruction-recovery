// task: Vector AXPY (Y[i]=alpha*X[i]+Y[i]) using stream K for execution float
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* X, float* Y, float alpha, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= N) {
        return;
    }
    
    // Missing __syncthreads() here
    Y[idx] = alpha * X[idx] + Y[idx];
}
