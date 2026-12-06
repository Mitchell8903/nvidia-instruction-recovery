// task: Compute 1D C2R float IFFT (radix-2)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   in - input array of complex floats, out - output array of real floats
// bounds: in and out arrays are at least n/2 elements long
// launch: grid size must be 1, block size must be 2^k for k >= 0

__device__ float cabs(float x, float y) {
    return sqrtf(x * x + y * y);
}

__device__ void cmul(float& x1, float& y1, float x2, float y2) {
    float t = x1 * x2 - y1 * y2;
    y1 = x1 * y2 + y1 * x2;
    x1 = t;
}

extern "C" __global__ void kernel_entry(float* in, float* out, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n / 2) return;

    float re = 0.0f;
    float im = 0.0f;
    for (int i = 0; i < n; i += 2) {
        int j = __ffs(i + idx);
        cmul(re, im, in[i], in[i + 1]);
    }
    out[idx + 1] = re / n; // OOB write
}
