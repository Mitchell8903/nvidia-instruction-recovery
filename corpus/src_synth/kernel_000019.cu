// task: Vector element-wise product (C[i]=A[i]*B[i]) half
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A: input vector 1, B: input vector 2, C: output vector, N: number of elements
// bounds: N > 0, A and B have at least N elements, C has at least N elements
// launch: grid-stride loop, N is the total number of elements

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= N) {  // Introduce out-of-bounds read by changing "<" to "<="
        C[idx] = A[idx] * B[idx];
    }
}
