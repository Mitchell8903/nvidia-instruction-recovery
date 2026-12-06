// task: Count agents by their current health status (int)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const int* agents, const int* health_thresholds, int* counts, int num_agents, int num_thresholds) {
    __shared__ int shared_counts[32];

    if (threadIdx.x >= num_thresholds) return;

    shared_counts[threadIdx.x] = 0;
    __syncthreads();

    for (long long i = blockIdx.x * blockDim.x + threadIdx.x; i <= num_agents; i += blockDim.x * gridDim.x) { // out-of-bounds write here
        if (agents[i] <= health_thresholds[threadIdx.x]) {
            atomicAdd(&shared_counts[threadIdx.x], 1);
        }
    }

    __syncthreads();

    int temp = 0;
    for (int j = 16; j > 0; j >>= 1) {
        if (threadIdx.x < j) {
            temp += shared_counts[threadIdx.x + j];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        counts[blockIdx.x] = temp;
    }
}
