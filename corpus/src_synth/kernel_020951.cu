// task: Tensor element-wise modulo operation (int)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   a: input tensor 1, b: input tensor 2, c: output tensor, n: number of elements
// bounds: a and b must be at least n elements long; c must have space for n elements
// launch: grid-stride loop, one thread per element

extern "C" __global__ void kernel_entry(int* a, int* b, int* c, size_t n) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n) { // Injected out-of-bounds read vulnerability
        c[idx] = a[idx] % b[idx];
    }
}
