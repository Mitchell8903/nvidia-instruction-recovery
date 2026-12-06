// task: Compute 1D out-of-place float2 FFT (throughput optimized for large N)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: input array of complex numbers, output: output array of complex numbers
// bounds: input and output arrays are at least length N
// launch: gridDim.x * blockDim.x must be a power of 2
extern "C" __global__ void kernel_entry(float2* input, float2* output, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // Load data to shared memory
    __shared__ float2 sdata[512];
    sdata[threadIdx.x] = input[idx];
    __syncthreads();

    // Butterfly operations
    int stride = 1;
    while (stride < N) {
        int j = idx ^ stride;
        if (j > idx) {
            output[idx] = make_float2(sdata[idx].x + sdata[j].x, sdata[idx].y - sdata[j].y);
            output[j] = make_float2(sdata[idx].y + sdata[j].y, sdata[idx].x - sdata[j].x);
        }
        stride *= 2;
    }

    __syncthreads();
}
