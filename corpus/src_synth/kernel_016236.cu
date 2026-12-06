// task: Update agent age (int)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* agents_age, int update_value, int num_agents) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_agents) return;

    agents_age[idx] += update_value;  // Missing __syncthreads()
}
