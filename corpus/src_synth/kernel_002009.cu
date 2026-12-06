// task: Compute 1D in-place float2 split-radix FFT using shared memory for stages
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   x (input/output array of complex numbers), n (length of the array)
// bounds: n must be a power of 2, n >= 16
// launch: gridDim.x * blockDim.x == n/8

extern "C" __global__ void kernel_entry(float2* x, int n) {
    extern __shared__ float s[];
    const int tid = threadIdx.x;
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid >= n / 2) return; // Only process the first half

    // Load data into shared memory
    s[tid] = x[gid].x;
    s[tid + n / 2] = x[gid].y;

    float real, imag;

    for (int stride = 1; stride < n / 8; stride *= 4) {
        const int j = gid * stride * 8;
        const float angle = -2.0f * M_PI * j / n;
        const float cos_val = __cosf(angle);
        const float sin_val = __sinf(angle);

        for (int k = 0; k < 4; ++k) {
            real = s[tid + k * stride];
            imag = s[tid + k * stride + n / 2];

            // Butterfly operation
            s[tid + k * stride] = real + cos_val * imag - sin_val * real;
            s[tid + k * stride + n / 2] = imag + cos_val * real + sin_val * imag;

            // Remove the synchronization barrier here to introduce WAR race
        }
    }

    // Write back to global memory
    x[gid].x = s[tid];
    x[gid].y = s[tid + n / 2];
}
