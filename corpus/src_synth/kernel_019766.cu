// task: Transpose a 4x4 matrix (float, _in_place_ shared memory).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A - input/output matrix of size 16 floats, shared mem - scratch space
// bounds: none; assumes a 4x4 matrix layout in shared mem is always valid
// launch: grid stride loop; no bound checks needed since matrix size is fixed

__device__ void transpose_shared(float* A, float* shared) {
    long long idx = threadIdx.x * 4 + threadIdx.y;
    shared[idx] = A[idx];
    if (threadIdx.x < 2) { __syncthreads(); } // Divergent barrier

    for (int i = 0; i < 4; ++i) {
        if (threadIdx.x != i && threadIdx.y != i) {
            float val = shared[i * 4 + threadIdx.y];
            float dest_val = shared[threadIdx.x * 4 + i];
            A[i * 4 + threadIdx.y] = dest_val;
            A[threadIdx.x * 4 + i] = val;
        }
    }
}

extern "C" __global__ void kernel_entry(float* A, float* shared) {
    transpose_shared(A, shared);
}
