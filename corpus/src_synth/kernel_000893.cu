// task: Absolute Value activation (y = abs(x)), float32, in-place.
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* x, int n) {
    const long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }
    x[i] = fabsf(x[i]);
}
