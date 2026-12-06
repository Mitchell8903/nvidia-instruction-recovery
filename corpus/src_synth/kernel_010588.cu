// task: Calculate the mean of an array of floats using a warp-level reduction.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input float array, output mean float pointer
// bounds: input array size must be divisible by 32
// launch: gridDim.x * blockDim.x must be at least the size of the input array

__device__ __forceinline__
float warpReduceSum(float val) {
    for (int offset = warpSize / 2; offset > 0; offset /= 2)
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    return val;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int size) {
    extern __shared__ float sdata[];

    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    // Bounds check
    if (i >= size) return;

    // Load data into shared memory
    sdata[tid] = input[i];
    __syncthreads();

    // Warp-level reduction
    float sum = warpReduceSum(sdata[tid]);

    // Write result for this block to global memory
    if (tid == 0)
        output[blockIdx.x] = sum;
}
