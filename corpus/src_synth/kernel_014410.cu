// task: 1D forward Db2 DWT with explicit filter application (float, low-pass)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   x[] - input array, n - length of input array
// bounds: n is power of 2
// launch: grid size = 1, block size = n/2
extern "C" __global__ void kernel_entry(float* x, int n) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x * blockDim.x + tid;

    if (bid >= n) return;

    __shared__ float s_x[512];

    // Load data into shared memory
    s_x[tid] = x[bid];
    __syncthreads();

    // Explicitly apply Db2 DWT filter for low-pass component
    if (tid < 256) {
        float a = s_x[tid];
        float b = s_x[tid + 256]; // Out-of-bounds read
        float c = a - b;
        float d = a + b;
        x[bid] = 0.3827 * d - 0.1914 * c; // Low-pass component
    }
    __syncthreads();
}
