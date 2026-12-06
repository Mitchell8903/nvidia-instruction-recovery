// task: Vector add using shared memory for C (C[i]=A[i]+B[i]) float
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int N) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int stride = blockDim.x;

    extern __shared__ float s_A[];
    extern __shared__ float s_B[];

    int idx = bid * blockDim.x + tid;

    if (idx < N) {
        s_A[tid] = A[idx];
        // Removed __syncthreads()
        C[idx] = s_A[tid] + s_B[tid];
    }
}
