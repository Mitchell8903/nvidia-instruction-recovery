// task: Cooperative group-level collective sum for elements of a vector (float32).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   float *input - input vector to sum
// bounds: input size must be divisible by block size
// launch: gridDim.x * blockDim.x must be equal to the size of input

__device__ __forceinline__ float warpReduce(float val) {
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    }
    return val;
}

extern "C" __global__ void kernel_entry(float *input) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    float temp = (tid < blockDim.x) ? input[tid] : 0.0f;

    for (int stride = blockDim.x; stride > warpSize; stride /= 2) {
        if (tid < stride / 2) {  // Remove __syncthreads()
            temp += __shfl_down_sync(0xFFFFFFFF, temp, stride / 2);
        }
        __syncthreads();  // Add back __syncthreads() here
    }

    input[tid] = warpReduce(temp);
}
