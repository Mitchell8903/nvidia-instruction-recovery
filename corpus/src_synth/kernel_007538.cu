// task: Calculate and apply global damping force to all particle velocities (float3)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   dv_out - output velocity array, dv_in - input velocity array, damp - damping factor
// bounds: dv_out and dv_in have the same size, which is the number of particles
// launch: gridDim.x * blockDim.x >= number_of_particles

extern "C" __global__ void kernel_entry(float3* dv_out, const float3* dv_in, float damp) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < dv_out->x) {
        dv_out[idx].x = dv_in[idx].x * damp; // Removed __syncthreads()
        dv_out[idx].y = dv_in[idx].y * damp;
        dv_out[idx].z = dv_in[idx].z * damp;
    }
}
