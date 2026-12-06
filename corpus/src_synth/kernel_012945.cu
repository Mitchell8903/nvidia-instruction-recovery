// task: Vectorized copy of float4 elements (C[i:i+3]=A[i:i+3])
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A: input float4 array, C: output float4 array, N: number of elements to copy
// bounds: 0 <= i < N implies A[i] and C[i] are valid
// launch: minimum block size 1, maximum grid size limited by device memory

extern "C" __global__ void kernel_entry(float4* A, float4* C, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= N) {  // out-of-bounds write: i <= N instead of i < N
        C[idx] = A[idx];
    }
}
