// task: 1D inverse Db6 DWT on float data (out-of-place)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   d_in: input data, d_out: output data, N: size of array
// bounds: N must be a power of 2
// launch: gridDim.x = (N + blockDim.x - 1) / blockDim.x; blockDim.x must be power of 2

extern "C" __global__ void kernel_entry(float* d_in, float* d_out, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float x0 = d_in[idx];
    float x1 = d_in[idx + N / 2];

    // Inverse Db6 DWT coefficients
    float y0 = (x0 - x1) * 0.382683432f;
    float y1 = (x0 + x1) * 0.923879532f;

    d_out[idx] = y0;
    d_out[idx + N / 2] = y1;
    d_out[idx + N / 2 + 1] = y1; // Out-of-bounds write
}
