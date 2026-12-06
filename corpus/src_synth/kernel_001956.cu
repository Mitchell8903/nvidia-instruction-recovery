// task: Compute 1D out-of-place half2 radix-2 FFT
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Implement radix-2 FFT here
    // Use shared memory for intermediate results
    __shared__ float sharedMem[512];

    // Load data into shared memory
    sharedMem[threadIdx.x] = input[idx];
    __syncthreads();

    // Perform butterfly operations
    int stride = 1;
    while (stride < n) {
        __syncthreads();
        int partner = idx ^ stride;
        if (partner >= n) break;
        float temp = sharedMem[partner]; // oob_read here
        sharedMem[partner] = sharedMem[idx] - temp;
        sharedMem[idx] += temp;
        stride *= 2;
    }

    // Store result back to global memory
    output[idx] = sharedMem[idx];
}
