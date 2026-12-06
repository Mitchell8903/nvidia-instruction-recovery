// task: Vector add with constant (float, C[i]=A[i]+s)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A - input array, s - scalar value, C - output array
// bounds: A and C must be of the same length and non-empty
// launch: grid size = ceil(len(A)/block_size), block size > 0

__device__ float add_with_constant(float a, float s) {
    return a + s;
}

extern "C" __global__ void kernel_entry(const float* A, float s, float* C, int len) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index <= len) {  // Out-of-bounds write vulnerability
        C[index] = add_with_constant(A[index], s);
    }
}
