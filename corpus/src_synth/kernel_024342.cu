// task: Extrapolate 1D float array using a cubic polynomial fit
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   x[] - input x values (float)
//        y[] - output y values (float)
//        n   - number of data points (int)
// bounds: 0 <= i < n for all accesses to x and y
// launch: grid stride loop; assume power-of-2 block size

__device__ float cubic_interpolate(float a, float b, float c, float d, float x) {
    return a + b * x + c * x * x + d * x * x * x;
}

extern "C" __global__ void kernel_entry(float* x, float* y, int n) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= n - 3 || i < 1) return; // Edge cases

    float h = x[1] - x[0];
    float a = (y[i+2] - y[i]) / (h * h * h) -
              (y[i+1] - y[i-1]) / (h * h);
    float b = (y[i+3] - y[i-1]) / (2 * h * h) -
              (y[i+2] + y[i-2] - 2 * y[i]) / (h * h);
    float c = -(y[i+2] - 2 * y[i+1] + y[i]) / (h * h);
    float d = y[i];

    if (threadIdx.x < blockDim.x - 1) __syncthreads(); // Divergent barrier

    y[i] = cubic_interpolate(a, b, c, d, i - x[0]);
}
