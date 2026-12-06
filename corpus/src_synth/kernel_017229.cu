// task: Compute surface tension forces for SPH particles (float density, float color_field_gradient, float surface_tension_coeff)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float compute_force(float density, float color_grad) {
    return density * color_grad * 0.5f; // Simplified surface tension formula
}

extern "C" __global__ void kernel_entry(
    const float* d_density,
    const float* d_color_grad,
    float* d_surface_tension,
    int n_particles
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= n_particles) {
        return;
    }

    __shared__ float shared_density[256];
    __shared__ float shared_color_grad[256];

    // Load data into shared memory with bounds check
    int local_idx = threadIdx.x % 256;
    if (local_idx < n_particles) {
        shared_density[local_idx] = d_density[idx];
        shared_color_grad[local_idx] = d_color_grad[idx];
    }
    __syncthreads();

    // Compute force using shared data
    float force = compute_force(shared_density[local_idx], shared_color_grad[local_idx]);

    // Store result back to global memory with bounds check
    if (idx < n_particles) {
        d_surface_tension[idx] = force; // Injected WAW race here by removing the atomic write
    }
}
