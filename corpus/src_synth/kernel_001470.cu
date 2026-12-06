// task: Element-wise minimum of two tensors (C=min(A,B)) for float32.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A - input tensor A, B - input tensor B, C - output tensor C, N - number of elements
// bounds: A and B must be at least N elements long, C must have space for N elements
// launch: Must launch with grid size 1, block size N (or a multiple thereof)
extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= N) C[idx] = min(A[idx], B[idx]); // Introduce out-of-bounds read
}
