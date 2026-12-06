// task: Perform out-of-place C2R IFFT for float2 input to float output (unpacked)
// injection_type: war_data_race

// args:   x: input float2 array; n: length of array; stride: stride between elements in x; y: output float array
// bounds: n is a power of 2, stride >= 1
// launch: n blocks per grid, each block has 512 threads

#include <cuda_runtime.h>

__device__ float2 complex_mult(float2 a, float2 b) {
    return make_float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

extern "C" __global__ void kernel_entry(float2* x, int n, int stride, float* y) {
    const long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    long long j = i;
    float2 z = make_float2(x[j].x, 0);
    for (int s = 1; s < n; s <<= 1) {
        const float2 w = make_float2(cos(-2 * M_PI * j / (2 * s)), sin(-2 * M_PI * j / (2 * s)));
        long long k;
        for (k = 0; k < s; ++k) {
            float2 t = complex_mult(w, x[i + stride * (k + s)]);
            z.x += t.x;
            z.y += t.y;
        }
        j >>= 1;
    }

    y[i] = z.x / n; // Removed __syncthreads() here
}
