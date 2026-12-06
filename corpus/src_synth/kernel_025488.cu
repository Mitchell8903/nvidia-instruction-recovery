// task: Perform tensor broadcasting for element-wise operations (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A [input tensor 1], B [input tensor 2], C [output tensor]
// bounds: A and B have the same dimensions, C has the same dimensions as A and B
// launch: Linear launch with grid stride loop

__device__ float broadcast(float a, float b) {
    return a + b; // Example operation: element-wise addition
}

extern "C" __global__ void kernel_entry(const float* A, const float* B, float* C, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx <= N) {  // Injection: Change '<' to '<=' to allow out-of-bounds write
        C[idx] = broadcast(A[idx], B[idx]);
    }
}
