// task: Apply an external uniform magnetic field to charged particles (double)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   bFieldX, bFieldY, bFieldZ - components of the magnetic field in a double
// bounds: None
// launch: Grid stride loop over all particles

extern "C" __global__ void kernel_entry(const double* positions, const double* velocities, const double bFieldX, const double bFieldY, const double bFieldZ, double* output) {
    long long particleIndex = blockIdx.x * blockDim.x + threadIdx.x;
    if (particleIndex < gridDim.x * blockDim.x) {
        // Read position and velocity
        double x = positions[particleIndex * 3];
        double y = positions[particleIndex * 3 + 1];
        double z = positions[particleIndex * 3 + 2];
        double vx = velocities[particleIndex * 3];
        double vy = velocities[particleIndex * 3 + 1];
        double vz = velocities[particleIndex * 3 + 2];

        // Apply magnetic force
        if (threadIdx.x % 2 == 0) {
            double fx = bFieldY * vz - bFieldZ * vy;
            double fy = bFieldZ * vx - bFieldX * vz;
            double fz = bFieldX * vy - bFieldY * vx;

            // Write output
            output[particleIndex] = fx * 0.5;  // Example: scaling the force by 0.5 for demonstration
        } else {
            __syncthreads();
        }
    }
}
