// task: Weighted sum of two float vectors (C[i]=alpha*A[i]+beta*B[i])
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   alpha: scaling factor for vector A, beta: scaling factor for vector B, C: output vector, A: input vector 1, B: input vector 2, N: number of elements in vectors
// bounds: N must be a multiple of blockDim.x and gridDim.x
// launch: threads per block should be a divisor of N
extern "C" __global__ void kernel_entry(float* C, const float* A, const float* B, int N, float alpha, float beta) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < N) {
        __syncthreads(); // Moved here to create a RAW race
        C[idx] = alpha * A[idx] + beta * B[idx];
    }
}
