// task: Symmetric difference of two fixed-size int arrays using XOR.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A (input array 1), B (input array 2), result (output array)
// bounds: A and B are at least N elements, result is at least N elements.
// launch: N threads per block, any grid size.

__device__ int xor_reduce(int a, int b) {
    return a ^ b;
}

extern "C" __global__ void kernel_entry(const int* A, const int* B, int* result, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= N) {  // Change from "<" to "<="
        result[idx] = xor_reduce(A[idx], B[idx]);
    }
}
