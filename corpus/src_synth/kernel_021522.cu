// task: Update float follower salp positions using __fadd_rn for precision
// injection_type: safe

#include <cuda_runtime.h>

// args:   prev_positions (input) - previous positions of followers
// bounds: prev_positions is a 2D array with dimensions gridDim.x * blockDim.x and gridDim.y * blockDim.y
// launch: gridDim.x * blockDim.x == number_of_followers, gridDim.y == 1

__device__ float __fadd_rn(float a, float b) {
    return __hadd(a, b);
}

extern "C" __global__ void kernel_entry(float* prev_positions, float* new_positions, int num_followers) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= num_followers) {
        return;
    }
    
    // Bounds check for accessing prev_positions
    if (idx < 0 || idx >= num_followers) {
        return;
    }
    
    // Update follower position using __fadd_rn for precision
    new_positions[idx] = __fadd_rn(prev_positions[idx], 1.0f);
}
