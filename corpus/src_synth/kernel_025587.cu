// task: Compute Hadamard product of two tensors (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   a - input tensor 1
//        b - input tensor 2
//        c - output tensor
// bounds: a, b, and c must be of the same size
// launch: gridDim.x * blockDim.x >= size

extern "C" __global__ void kernel_entry(float* a, float* b, float* c, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= size) {  // Introduce out-of-bounds read
        c[idx] = a[idx] * b[idx];
    }
}
