// task: Matrix diagonal extraction (C[i]=A[i,i])
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A - input matrix, C - output vector
// bounds: A is square with dimensions N x N
// launch: 1 block of size N

extern "C" __global__ void kernel_entry(float* A, float* C, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        // Remove the synchronization barrier
        // __syncthreads();
        C[idx] = A[idx * N + idx];
    }
}
