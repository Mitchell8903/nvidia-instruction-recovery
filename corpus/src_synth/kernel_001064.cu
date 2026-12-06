// task: Fused element-wise operations: A*B + C*D + E, float32.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A: input array 1, B: input array 2, C: input array 3, D: input array 4, E: scalar value, out: output array
// bounds: A, B, C, D have the same size. out is at least as large as A, B, C, D.
// launch: gridDim.x * blockDim.x == size of A, B, C, D

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, float* D, float E, float* out) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < A[0]) {
        // Removed the synchronization barrier
        out[idx] = A[idx] * B[idx] + C[idx] * D[idx] + E;
    }
}
