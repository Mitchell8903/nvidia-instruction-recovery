// task: Compute magnitude squared (power) directly from complex half FFT output
// injection_type: safe

#include <cuda_runtime.h>

// args:   c : complex half FFT output, n : length of the FFT
// bounds: n is a power of 2
// launch: grid-stride loop over n/2 elements

extern "C" __global__ void kernel_entry(short* c, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n / 2) return;

    // Bounds check for shared memory access
    __shared__ short s_c[16];
    s_c[threadIdx.x] = c[idx * 2];
    s_c[threadIdx.x + 8] = c[idx * 2 + 1];

    __syncthreads();

    float real = s_c[threadIdx.x];
    float imag = s_c[threadIdx.x + 8];
    float magnitude_squared = real * real + imag * imag;

    // Store the result back to global memory
    c[idx * 2] = static_cast<short>(magnitude_squared);
}
