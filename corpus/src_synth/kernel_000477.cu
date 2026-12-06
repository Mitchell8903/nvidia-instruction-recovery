// task: Vector AXPY (Y[i]=alpha*X[i]+Y[i]) with complex alpha float
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* X, float* Y, float alpha, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        Y[idx] += alpha * X[idx]; // Removed the __syncthreads() here
    }
}
