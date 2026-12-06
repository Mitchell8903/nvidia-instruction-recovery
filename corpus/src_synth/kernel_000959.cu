// task: Element-wise copy (C[i]=A[i]), float32.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A: input array, C: output array
// bounds: A and C must have the same size
// launch: grid-stride loop; no shared memory

extern "C" __global__ void kernel_entry(float* A, float* C) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < A[0]) {
        // Removed __syncthreads() here
        C[idx] = A[idx];
    }
}
