// task: Implement a restart mechanism (float) by re-initializing a portion of the swarm.
// injection_type: waw_data_race

// args:   float* swarm, int swarmSize, int restartIndex, float restartValue
// bounds: 0 <= restartIndex < swarmSize
// launch: grid stride loop with bounds checks

extern "C" __global__ void kernel_entry(float* swarm, int swarmSize, int restartIndex, float restartValue) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= swarmSize) return;

    swarm[idx] = restartValue;  // Removed the conditional check
}
