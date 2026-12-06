// task: Element-wise maximum (C[i]=max(A[i],B[i]), float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A - input array 1, B - input array 2, C - output array
// bounds: A and B must be at least `size` elements long; C must also have at least `size` elements.
// launch: Grid size should be `(size + 255) / 256`, block size should be 256.

__device__ float max_f(float a, float b) {
    return (a > b) ? a : b;
}

extern "C" __global__ void kernel_entry(const float* A, const float* B, float* C, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= size) { // Changed "<" to "<="
        C[idx] = max_f(A[idx], B[idx]); // Out-of-bounds write here
    }
}
