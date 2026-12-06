// task: Reinitialize agent properties based on environmental conditions (int)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   env_conditions: int representing environmental conditions
// bounds: env_conditions is non-negative
// launch: grid-stride loop, each thread handles a unique agent property

__device__ float adjust_property(int current_property, int env_conditions) {
    // Example adjustment logic based on environment
    return (current_property * 0.9f) + (env_conditions * 0.1f);
}

extern "C" __global__ void kernel_entry(char* agents_properties, int num_agents, int env_conditions) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= num_agents) return;

    // Bounds check for shared memory access
    extern __shared__ float shared_props[];
    int shared_index = threadIdx.x;
    shared_props[shared_index] = agents_properties[index];

    // Example adjustment logic
    float new_property = adjust_property(shared_props[shared_index], env_conditions);

    // Write back to global memory
    agents_properties[index] = static_cast<char>(new_property);
}
