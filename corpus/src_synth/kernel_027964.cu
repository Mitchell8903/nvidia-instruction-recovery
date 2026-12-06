// task: Inverse DFT (IDFT) direct calculation for `float` data (small N)
// injection_type: safe

#include <cuda_runtime.h>

// args:   x[] - input complex numbers in float array, n - size of the array
// bounds: n must be a power of 2 and <= 1024
// launch: gridDim.x = ceil(n / blockDim.x), blockDim.x = power of 2, n divisible by blockDim.x

extern "C" __global__ void kernel_entry(float* x, int n) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int gid = bid * blockDim.x + tid;

    if (gid >= n) return;

    float re = 0.0f, im = 0.0f;
    for (int k = 0; k < n; ++k) {
        float angle = -2.0f * M_PI * k * gid / n;
        re += x[k] * cos(angle);
        im += x[k] * sin(angle);
    }

    __syncthreads();

    x[gid] = re / static_cast<float>(n);
}
