// task: Update agent internal energy from food consumption (int)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ void update_energy(int* agent_energy, int food_consumed) {
    if (threadIdx.x >= gridDim.x * blockDim.x || blockIdx.x >= gridDim.y * blockDim.y) return;
    long long index = (blockIdx.y * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x;
    __syncthreads();
    agent_energy[index] = food_consumed;  // Injected non-atomic write
}

extern "C" __global__ void kernel_entry(int* agent_energy, int food_consumed) {
    update_energy(agent_energy, food_consumed);
}
