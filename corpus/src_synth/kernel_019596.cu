// task: Accumulate JtJ block for point parameters in Hessian matrix (float).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A - input data (float*), N - size of the data array (int)
// bounds: A is a valid pointer, N >= 0
// launch: grid-stride loop, linear index

__device__ void accumulateJtJ(float* JtJ, float* A, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        atomicAdd(&JtJ[idx], A[idx] * A[idx]); // Removed __syncthreads()
    }
}

extern "C" __global__ void kernel_entry(float* JtJ, float* A, int N) {
    accumulateJtJ(JtJ, A, N);
}
