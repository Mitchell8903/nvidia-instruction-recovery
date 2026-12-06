// task: General: Perform element-wise addition of two float arrays
// injection_type: safe

#include <cuda_runtime.h>

// args:   a (input array 1), b (input array 2), c (output array)
// bounds: 0 <= i < N, where N is the size of the arrays
// launch: grid stride loop with dynamic shared memory if needed

extern "C" __global__ void kernel_entry(float* a, float* b, float* c, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        c[idx] = a[idx] + b[idx];
    }
}
