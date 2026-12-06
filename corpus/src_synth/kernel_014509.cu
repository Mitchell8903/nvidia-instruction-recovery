// task: 1D inverse Haar DWT with explicit high-pass filter (float, in-place)
// injection_type: safe

#include <cuda_runtime.h>

// args:   data - input/output array of length N, stride - stride between elements
// bounds: N must be a power of 2
// launch: gridDim.x * blockDim.x = N / 2
extern "C" __global__ void kernel_entry(float* data, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = blockDim.x << 1;

    if (idx < N) {
        float hi_pass = data[idx] - data[idx + stride];
        data[idx] += hi_pass;
        data[idx + stride] = hi_pass;
    }
}
