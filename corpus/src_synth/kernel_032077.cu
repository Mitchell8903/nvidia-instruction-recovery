// task: Update vehicle states using a global vehicle list and sparse updates (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   vehicles_ptr: pointer to an array of vehicle states (float*), updates_ptr: pointer to an array of sparse updates (float*), num_updates: number of sparse updates (int)
// bounds: vehicles_ptr is a valid pointer, updates_ptr is a valid pointer, 0 <= num_updates < gridDim.x * blockDim.x
// launch: one block with threads equal to the number of updates

__device__ float clamp(float value, float min_value, float max_value) {
    if (value < min_value) return min_value;
    if (value > max_value) return max_value;
    return value;
}

extern "C" __global__ void kernel_entry(float* vehicles_ptr, const float* updates_ptr, int num_updates) {
    long long update_index = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (update_index <= num_updates) {  // Out-of-bounds write vulnerability
        float& vehicle_state = vehicles_ptr[update_index];
        float update_value = updates_ptr[update_index];
        
        // Apply sparse update to vehicle state
        vehicle_state += update_value;  // Out-of-bounds write
        
        // Clamp the vehicle state within valid bounds
        vehicle_state = clamp(vehicle_state, 0.0f, 100.0f);
    }
}
