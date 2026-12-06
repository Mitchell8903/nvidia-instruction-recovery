// task: 1D forward Db2 DWT on float data (out-of-place)
// injection_type: safe

#include <cuda_runtime.h>

// args:   in: input array of floats; out: output array of floats; N: length of arrays
// bounds: N must be a power of 2
// launch: gridDim.x * blockDim.x >= N, blockDim.x must be even

extern "C" __global__ void kernel_entry(float* in, float* out, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // Perform DWT step
    float a = 0.5f * (in[idx] + in[idx ^ 1]);
    float d = 0.5f * (in[idx] - in[idx ^ 1]);

    out[idx] = a;
    out[idx ^ 1] = d;
}
