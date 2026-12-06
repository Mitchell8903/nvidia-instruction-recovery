// task: Apply a filtering operation to velocity field for LES (float3)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   vel_field: input velocity field, vel_filtered: output filtered velocity field
// bounds: vel_field is of size [nx * ny * nz], vel_filtered is of the same size
// launch: 1D block with blockDim.x threads, gridDim.x blocks covering the entire array

__device__ float3 filter(float3 velocity) {
    // Example filtering operation: smooth the velocity
    return make_float3(velocity.x * 0.9f + 0.1f,
                       velocity.y * 0.9f + 0.1f,
                       velocity.z * 0.9f + 0.1f);
}

extern "C" __global__ void kernel_entry(float* vel_field, float* vel_filtered, int nx, int ny, int nz) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < nx * ny * nz) {
        // Calculate 3D index
        int x = idx % nx;
        int y = (idx / nx) % ny;
        int z = idx / (nx * ny);
        
        // Load velocity from global memory
        float3 vel = make_float3(vel_field[idx * 4 + 0], 
                                 vel_field[idx * 4 + 1],
                                 vel_field[idx * 4 + 2]);
        
        // Apply filtering operation
        float3 filtered_vel = filter(vel);
        
        // Store result in global memory
        vel_filtered[idx] = filtered_vel.x;
        vel_filtered[idx + nx * ny * nz + 1] = filtered_vel.y; // OOB write
        vel_filtered[idx + nx * ny * nz * 2] = filtered_vel.z;
    }
}
