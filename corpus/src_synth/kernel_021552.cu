// task: Update float worker positions towards the current pyramid apex
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   worker_positions (float pointer to 3D positions), apex_position (const float pointer to apex position)
// bounds: worker_positions points to valid memory for num_workers elements, apex_position points to a single element
// launch: gridDim.x * blockDim.x == num_workers

extern "C" __global__ void kernel_entry(float* worker_positions, const float* apex_position) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= 0 && idx <= blockDim.x * gridDim.x) { // oob_write vulnerability
        float dx = apex_position[0] - worker_positions[idx * 3];
        float dy = apex_position[1] - worker_positions[idx * 3 + 1];
        float dz = apex_position[2] - worker_positions[idx * 3 + 2];
        
        float distance = sqrtf(dx * dx + dy * dy + dz * dz);
        
        if (distance > 0.0f) {
            float factor = 0.05f; // update factor
            worker_positions[idx * 3] += factor * dx / distance;
            worker_positions[idx * 3 + 1] += factor * dy / distance;
            worker_positions[idx * 3 + 2] += factor * dz / distance;
        }
    }
}
