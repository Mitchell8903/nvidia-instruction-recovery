// task: Update environment state based on agent property average (float)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ __forceinline__
float average(float a, float b, float c) {
    return (a + b + c) / 3.0f;
}

extern "C" __global__ void kernel_entry(float* env_state, const float* agent_props, int num_agents) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < num_agents) {
        float avg_prop = average(agent_props[idx], agent_props[(idx + 1) % num_agents], agent_props[(idx + 2) % num_agents]);
        atomicAdd(env_state, avg_prop);
    }
}
