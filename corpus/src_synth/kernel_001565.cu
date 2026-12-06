// task: Warp-level softmax for half precision
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float* input, int n, float* output
// bounds: none
// launch: grid-stride loop, shared memory size = 256 * sizeof(float)

extern "C" __global__ void kernel_entry(float* input, int n, float* output) {
    extern __shared__ float sdata[];

    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    if (i < n) {
        sdata[tid] = input[i];
    } else {
        sdata[tid] = 0.0f;
    }
    __syncthreads();

    // Warp-level reduction to find the max value
    int s = blockDim.x / warpSize;
    while (s > 0) {
        if (tid < s) {
            float max_val = fmaxf(sdata[tid], sdata[tid + s]);
            sdata[tid] = max_val; // Non-atomic write instead of atomicAdd/atomicExch/atomicCAS
        }
        __syncthreads();
        s >>= 1;
    }

    // Warp-level softmax
    if (tid == 0) {
        float sum = 0.0f;
        for (int j = 0; j < blockDim.x; ++j) {
            sum += expf(sdata[j]);
        }
        __syncthreads();
        sdata[tid] = expf(sdata[tid]) / sum;
    }

    // Broadcast the result to all threads in the warp
    __syncthreads();
    if (tid < blockDim.x) {
        output[i] = sdata[tid];
    }
}
