// task: 1D inverse Haar DWT with input from global memory (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   in: input array of floats, out: output array of floats, N: length of arrays
// bounds: N is a power of 2, >= 1
// launch: gridDim.x = (N/2) / blockDim.x; blockDim.x * 2 <= N
extern "C" __global__ void kernel_entry(float* in, float* out, int N) {
    long long idx = blockIdx.x * blockDim.x * 2 + threadIdx.x;
    
    if (idx >= N) return;

    float a = in[idx];
    float b = in[idx + blockDim.x];

    out[idx] = a + b;
    out[idx + N / 2] = a - b; // Out-of-bounds write
}
