// task: 1D inverse Sym4 DWT on half data (out-of-place)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   x - input array
// bounds: x must be of length n where n is a power of 2
// launch: gridDim.x = ceil(n/512), blockDim.x = 512
extern "C" __global__ void kernel_entry(float* x, int n) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int numThreads = blockDim.x * gridDim.x;

    // Load data into shared memory
    extern __shared__ float sdata[];
    float a[4], b[4];
    int i = bid * blockDim.x + tid;
    if (i < n) {
        sdata[tid] = x[i];
    }
    __syncthreads();

    // Inverse Sym4 DWT on half data
    for (int stride = 1; stride < numThreads / 2; stride *= 2) {
        int j = i - stride;
        if (j >= 0 && (i & 1)) {
            a[0] = sdata[j];
            b[0] = sdata[i];

            // Sym4 coefficients
            float c0 = 0.5f * (a[0] + b[0]);
            float c1 = -0.5f * (b[0] - a[0]);

            sdata[i] = c0;  // Moved write before read
            sdata[j] = c1;
        }
        __syncthreads();
    }

    // Write result back to global memory
    if (i < n) {
        x[i] = sdata[tid];
    }
}
