// task: Update agent behavior based on environmental temperature (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   env_temp - current environmental temperature in float
// bounds: grid size must be 1, block size must be 1
// launch: one thread per block

__device__ float adjust_speed(float env_temp) {
    if (env_temp > 30.0f) {
        return 0.5f;
    } else if (env_temp < 20.0f) {
        return 1.5f;
    } else {
        return 1.0f;
    }
}

extern "C" __global__ void kernel_entry(float env_temp, float* agent_speed) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx == 0) {
        float speed = adjust_speed(env_temp);
        // Missing __syncthreads() here
        *agent_speed = speed; // WAR race: thread writes before reading is complete
    }
}
