// task: Double precision calculation of force potential energy (fused multiply-add).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   r - double array of distances
// bounds: r points to valid memory for num_particles elements
// launch: grid-stride loop, one thread per particle

__device__ double fused_multiply_add(double a, double b, double c) {
    return __fmul_rn(a, b) + c;
}

extern "C" __global__ void kernel_entry(const double* r, double* result, int num_particles) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_particles) {
        return;
    }

    // Example: Calculate potential energy for a hypothetical system
    double distance = r[idx];
    double potential_energy = fused_multiply_add(distance, 1.0 / distance, -1.0);

    result[0] = potential_energy; // Injected WAW data race here
}
