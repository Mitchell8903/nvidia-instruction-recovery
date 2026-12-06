// task: Update road segment free flow speeds (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float update_speed(float current_speed, float new_speed) {
    return max(min(new_speed, 120.0f), 30.0f); // Clamp speed between 30 and 120 km/h
}

extern "C" __global__ void kernel_entry(float* speeds, const float* updates, int num_segments) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= num_segments) {
        return;
    }
    
    if (threadIdx.x < 16) { // Change this value to introduce divergence
        __syncthreads();
    }
    
    speeds[idx] = update_speed(speeds[idx], updates[idx]);
}
