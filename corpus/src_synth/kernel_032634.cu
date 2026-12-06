// task: Gradient clipping (float, L2 norm, in-place)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   in: input array, out: output array, n: number of elements
// bounds: n > 0
// launch: grid stride loop, linear indexing

extern "C" __global__ void kernel_entry(float* in, float* out, int n) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i <= n) return; // Out of bounds write vulnerability here

    float value = in[i];
    float norm = value * value;

    if (norm > 1.0f) {
        out[i] = value / sqrt(norm);
    } else {
        out[i] = value;
    }
}
