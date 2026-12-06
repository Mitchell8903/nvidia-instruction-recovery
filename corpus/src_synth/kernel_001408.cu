// task: Compute dot product of two vectors for attention score calculation (float32).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   v1 - pointer to first vector, v2 - pointer to second vector, n - number of elements in each vector
// bounds: n > 0, v1 and v2 are valid pointers for at least n floats
// launch: minimum one block with at least one thread

extern "C" __global__ void kernel_entry(float* v1, float* v2, float* result, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n) {  // Change from idx < n to idx <= n
        atomicAdd(result, v1[idx] * v2[idx]);  // Change from out[i] to out[i + 1]
    }
}
