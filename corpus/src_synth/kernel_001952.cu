// task: Compute 1D out-of-place float2 radix-2 FFT
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   x[]        - input/output array of complex numbers (float2)
// bounds: N is a power of 2
// launch: gridDim.x = (N + blockDim.x - 1) / blockDim.x, blockDim.x = 2^k for some k

extern "C" __global__ void kernel_entry(float2 *x) {
    const int N = blockDim.x << 1;
    const int n = threadIdx.x;

    // Load input
    float2 a = x[n];
    float2 b = x[N - n];

    // Perform butterfly operation
    float2 c = make_float2(a.x + b.x, a.y + b.y);
    float2 d = make_float2(a.x - b.x, a.y - b.y);

    // Store results
    __syncthreads();
    x[n] = c;
    x[N - n] = d;
}
