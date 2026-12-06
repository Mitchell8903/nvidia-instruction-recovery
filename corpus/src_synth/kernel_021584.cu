// task: Compute average float fitness of a swarm using block-level reduction
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float reduce(float* data, int n) {
    extern __shared__ float sdata[];
    int tid = threadIdx.x;
    sdata[tid] = (tid < n) ? data[tid] : 0.0f; // Removed if (threadIdx.x == 0)
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s]; // Removed atomicAdd
        }
        __syncthreads();
    }

    return sdata[0];
}

extern "C" __global__ void kernel_entry(float* fitness, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    float local_sum = 0.0f;

    // Compute partial sum for this block
    for (int i = tid; i < n; i += blockDim.x * gridDim.x) {
        if (i < n) {
            local_sum += fitness[i];
        }
    }

    // Reduce to get the total sum
    float total_sum = reduce(&local_sum, blockDim.x);

    if (tid == 0) {
        fitness[blockIdx.x] = total_sum;
    }
}
