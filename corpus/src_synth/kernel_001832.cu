// task: Element-wise square root and multiply for half precision
// injection_type: safe

#include <cuda_runtime.h>

// args:   a (input array), b (output array), n (number of elements)
// bounds: a, b must be valid pointers, n > 0
// launch: grid-stride loop, block size unlimited

extern "C" __global__ void kernel_entry(float* a, float* b, int n) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        b[i] = sqrtf(a[i]);
    }
}
