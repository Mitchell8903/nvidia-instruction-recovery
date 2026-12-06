// task: Compute timestep using CFL condition for all particles (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   dt_out - output array for computed timesteps
//        positions - input array of particle positions
//        velocities - input array of particle velocities
//        bounds - boundary dimensions (x_min, x_max, y_min, y_max, z_min, z_max)
// bounds: <bounds assumptions>
// launch: <launch contract>

__device__ float clamp(float value, float min_val, float max_val) {
    return fminf(fmaxf(value, min_val), max_val);
}

extern "C" __global__ void kernel_entry(float* dt_out, const float* positions, const float* velocities, const float* bounds) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < blockDim.x * gridDim.x) {
        float x_min = bounds[0];
        float x_max = bounds[1];
        float y_min = bounds[2];
        float y_max = bounds[3];
        float z_min = bounds[4];
        float z_max = bounds[5];
        
        float vx = velocities[idx * 3 + 0];
        float vy = velocities[idx * 3 + 1];
        float vz = velocities[idx * 3 + 2];
        
        float dx = clamp(positions[idx * 3 + 0] + vx, x_min, x_max) - positions[idx * 3 + 0];
        float dy = clamp(positions[idx * 3 + 1] + vy, y_min, y_max) - positions[idx * 3 + 1];
        float dz = clamp(positions[idx * 3 + 2] + vz, z_min, z_max) - positions[idx * 3 + 2];
        
        float dt = fminf(fminf(fabsf(dx / vx), fabsf(dy / vy)), fabsf(dz / vz));
        
        // Injected WAW race: write without atomicity
        dt_out[0] = dt; // All threads write to the same address (0)
    }
}
