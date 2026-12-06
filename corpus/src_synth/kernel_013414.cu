// task: Update particle attributes based on interaction with a scalar field (float3, float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   p - pointer to particle data (position, velocity, etc.)
// bounds: particles and field are accessed with indices [0, num_particles)
// launch: num_particles is a power of 2 for simplicity
extern "C" __global__ void kernel_entry(float* p, const float* field, int num_particles) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= num_particles) return;

    float3 pos = {p[idx * 4], p[idx * 4 + 1], p[idx * 4 + 2]};
    float field_value = field[(int)(pos.x * 10.0f)]; // Assuming field is sampled every 1 unit

    if (field_value < 0) {
        __syncthreads(); // Add synchronization barrier here
        p[idx * 4] += 1.0f; // Move particle in positive x direction
    } else {
        p[idx * 4] -= 1.0f; // Move particle in negative x direction
    }
}
