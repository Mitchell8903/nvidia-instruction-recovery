// task: Compute average acceleration of agents in a neighborhood (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   agent_positions: [N][3] - positions of N agents (x, y, z)
// bounds: 0 <= i < N for agent_positions[i]
// launch: grid size should be at least ceil(N/256), block size should be 256

extern "C" __global__ void kernel_entry(float* agent_positions, float* avg_acceleration, int N) {
    extern __shared__ float shared_accel[];
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;
    
    // Initialize shared memory
    shared_accel[threadIdx.x] = 0.0f;
    __syncthreads();
    
    float accel = 0.0f;
    for (int i = idx; i <= N; i += blockDim.x * gridDim.x) { // Change to i <= N
        float dx = agent_positions[i*3 + 0] - agent_positions[idx*3 + 0];
        float dy = agent_positions[i*3 + 1] - agent_positions[idx*3 + 1];
        float dz = agent_positions[i*3 + 2] - agent_positions[idx*3 + 2];
        accel += sqrtf(dx * dx + dy * dy + dz * dz);
    }
    
    shared_accel[threadIdx.x] = accel;
    __syncthreads();
    
    // Sum up shared memory values
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_accel[threadIdx.x] += shared_accel[threadIdx.x + s];
        }
        __syncthreads();
    }
    
    if (threadIdx.x == 0) {
        atomicAdd(avg_acceleration, shared_accel[0]);
    }
}
