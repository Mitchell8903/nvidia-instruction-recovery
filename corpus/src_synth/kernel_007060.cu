// task: Compute forces from external harmonic restraints (double)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   force_out: output buffer for computed forces (float*)
//         positions: input positions of particles (double*)
//         ref_positions: reference positions of particles (double*)
//         masses: masses of particles (float*)
//         num_particles: number of particles (int)
// bounds: 0 <= i < num_particles
// launch: grid-stride loop over particles

__device__ double distanceSquared(double x1, double y1, double z1, double x2, double y2, double z2) {
    return (x1 - x2) * (x1 - x2) + (y1 - y2) * (y1 - y2) + (z1 - z2) * (z1 - z2);
}

extern "C" __global__ void kernel_entry(float* force_out, double* positions, double* ref_positions, float* masses, int num_particles) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_particles) return;

    double x_pos = positions[idx * 3];
    double y_pos = positions[idx * 3 + 1];
    double z_pos = positions[idx * 3 + 2];

    double x_ref = ref_positions[idx * 3];
    double y_ref = ref_positions[idx * 3 + 1];
    double z_ref = ref_positions[idx * 3 + 2];

    double dx = x_pos - x_ref;
    double dy = y_pos - y_ref;
    double dz = z_pos - z_ref;

    double dist_squared = distanceSquared(x_pos, y_pos, z_pos, x_ref, y_ref, z_ref);
    if (dist_squared == 0.0) return; // Avoid division by zero

    double force_magnitude = masses[idx] / dist_squared;
    double fx = dx * force_magnitude;
    double fy = dy * force_magnitude;
    double fz = dz * force_magnitude;

    // Introduce raw data race here
    __threadfence(); // Replaced with nothing to allow read to race with write

    force_out[idx * 3] = fx;
    force_out[idx * 3 + 1] = fy;
    force_out[idx * 3 + 2] = fz;
}
