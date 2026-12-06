// task: Record agent decision history for policy learning (int)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ void record_decision(int *history, int index, int decision) {
    if (index >= 0 && index < blockDim.x * gridDim.x) {
        history[index] = decision;
    }
}

extern "C" __global__ void kernel_entry(int *history, long long capacity, int *decisions, long long num_decisions) {
    const long long thread_index = blockIdx.x * blockDim.x + threadIdx.x;
    for (long long i = 0; i < num_decisions; ++i) {
        record_decision(history, thread_index + i * blockDim.x * gridDim.x, decisions[i]);
        __syncthreads(); // Remove this barrier to introduce WAR
    }
}
