// task: PIC particle absorption at boundary (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float apply_boundary_condition(float value, float boundary_value) {
    return value > boundary_value ? boundary_value : value;
}

extern "C" __global__ void kernel_entry(char* particles, int n_particles, float boundary_value) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_particles) {
        return;
    }
    particles[idx] = apply_boundary_condition(particles[idx], boundary_value); // WAW race here
}
