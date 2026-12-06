// task: Transposed direct form II biquad filter for `float` audio
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* in, float* out, float* a, float* b, int n) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int gid = bid * blockDim.x + tid;

    if (gid >= n) return;

    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
    float w = 0.0f;

    for (int i = 0; i <= gid; ++i) { // Change from < to <=
        x = in[i];                    // Shift index by +1
        y += a[0] * x + b[1] * z - b[2] * w;
        z = y;
        w = x;
    }

    out[gid] = y;
}
