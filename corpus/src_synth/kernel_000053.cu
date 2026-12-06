// task: Vector reciprocal (B[i]=1.0/A[i]) float
// injection_type: waw_data_race

// args:   A - input array, B - output array, N - number of elements
// bounds: N > 0
// launch: grid-stride loop with shared memory for local processing

#include <cuda_runtime.h>

__device__ float reciprocal(float x) {
    return (x != 0.0f) ? 1.0f / x : 0.0f;
}

extern "C" __global__ void kernel_entry(const float* A, float* B, int N) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < N) {
        // Injected WAW race: replace atomicAdd with a plain write
        B[index] = reciprocal(A[index]);
        B[index] = reciprocal(A[index]);  // Plain non-atomic write to the same address
    }
}
