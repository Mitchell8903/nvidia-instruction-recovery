// task: Update vehicle states for a multi-lane road segment (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   float* states - array of vehicle states, each state is a 4D vector (x, y, vx, vy)
// bounds: lanes * cars_per_lane
// launch: gridDim.x = lanes, blockDim.x = cars_per_lane

__device__ void update_state(float& x, float& y, float& vx, float& vy, float dt) {
    x += vx * dt;
    y += vy * dt;
}

extern "C" __global__ void kernel_entry(float* states, float dt) {
    int lane = blockIdx.x;
    int car_idx = threadIdx.x;
    
    int idx = lane * blockDim.x + car_idx;
    
    if (idx >= gridDim.x * blockDim.x) return; // Bounds check
    
    __shared__ float local_states[4];
    
    local_states[0] = states[idx * 4 + 0]; // x
    local_states[1] = states[idx * 4 + 1]; // y
    local_states[2] = states[idx * 4 + 2]; // vx
    local_states[3] = states[idx * 4 + 3]; // vy
    
    update_state(local_states[0], local_states[1], local_states[2], local_states[3], dt);
    
    if (car_idx < blockDim.x / 2) { __syncthreads(); } // Divergent barrier
    
    states[idx * 4 + 0] = local_states[0];
    states[idx * 4 + 1] = local_states[1];
    states[idx * 4 + 2] = local_states[2];
    states[idx * 4 + 3] = local_states[3];
}
