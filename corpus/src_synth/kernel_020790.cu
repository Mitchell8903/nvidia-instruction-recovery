// task: Scalar multiplication of a vector (C[i]=alpha*A[i])
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   alpha - scalar multiplier, A - input vector, C - output vector
// bounds: none
// launch: none

__device__ float mul(float a, float b) {
    return a * b;
}

extern "C" __global__ void kernel_entry(float alpha, const float* A, float* C, int n) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (i < static_cast<long long>(n)) {
        // Removed __syncthreads()
        C[i] = mul(alpha, A[i]);
    }
}
