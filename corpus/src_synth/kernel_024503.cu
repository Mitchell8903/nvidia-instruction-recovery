// task: Compute Sum of Squared Errors (SSE) for float data using warp-level reduction.
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float reduce_warp(float x) {
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        x += __shfl_down_sync(0xFFFFFFFF, x, offset);
    }
    return x;
}

extern "C" __global__ void kernel_entry(const float* input_data, float* output_sse, int length) {
    extern __shared__ float sdata[];

    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    if (i < length) {
        sdata[tid] = input_data[i];
    } else {
        sdata[tid] = 0.0f;
    }
    // __syncthreads(); Removed the synchronization barrier

    float sum_squares = 0.0f;
    for (int j = tid; j < length; j += blockDim.x * gridDim.x) {
        sum_squares += sdata[j];
    }

    // Reduce within warp
    sum_squares = reduce_warp(sum_squares);

    // Write result to global memory
    if (tid == 0) {
        atomicAdd(output_sse, sum_squares);
    }
}
