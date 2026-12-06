// task: 1D Lifting Scheme DWT with scaling step (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   x: input data array, n: number of elements in x
// bounds: n must be a power of 2
// launch: grid size should match block size (n / blockDim.x)
extern "C" __global__ void kernel_entry(float *x, int n) {
    extern __shared__ float sdata[];

    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= n) return;

    // Load data into shared memory
    sdata[threadIdx.x] = x[idx];
    __syncthreads();

    // Perform lifting scheme DWT with scaling step
    for (int stride = 1; stride < n / 2; stride *= 2) {
        int i = threadIdx.x + blockIdx.x * blockDim.x;
        if (i >= n - stride) return;

        float a = sdata[i];
        float b = sdata[i + stride];

        // Prediction step
        sdata[i] = 0.5f * (a + b);
        __syncthreads();

        // Update step
        sdata[i + stride] = 0.5f * (b - a);
        __syncthreads();
    }

    // Store the result back to global memory
    x[idx] = sdata[threadIdx.x];
}
