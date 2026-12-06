// task: 1D forward Haar DWT with explicit high-pass filter (float, in-place)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   x - input/output array of float values
// bounds: x has at least 2 * blockDim.x elements
// launch: gridDim.x should be a power of two; blockDim.x must be even
extern "C" __global__ void kernel_entry(float* x, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x << 1;

    // Load data into shared memory
    extern __shared__ float sdata[];
    float a = x[idx];
    float b = x[idx + stride / 2];
    sdata[threadIdx.x] = a;
    sdata[threadIdx.x + blockDim.x] = b;
    __syncthreads();

    // Perform the Haar transform
    for (int s = blockDim.x; s >= 1; s >>= 1) {
        int j = threadIdx.x ^ s - 1;
        float c = (sdata[j] + sdata[j + 1]) * 0.5f;
        float d = (sdata[j] - sdata[j + 1]) * 0.7071067812f; // sqrt(2)/2
        if (threadIdx.x < s) {
            sdata[j] = c;
            sdata[j + 1] = d;
        }
        __syncthreads();
    }

    // Store the result back to global memory
    x[idx] = sdata[threadIdx.x]; // Removed atomicAdd/atomicExch/atomicCAS
    x[idx + stride / 2] = sdata[threadIdx.x + blockDim.x]; // Removed atomicAdd/atomicExch/atomicCAS
}
