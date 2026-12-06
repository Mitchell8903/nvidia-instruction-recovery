// task: Calculate potential energy for a simple harmonic angle (double)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   double* angles - input angles in radians, float* params - spring constants and equilibrium angles
// bounds: angles[i] is in the range [0, 2*pi), params[2*i], params[2*i+1] are valid for all i >= 0
// launch: grid-stride loop over angles, one thread per angle

__device__ double potential_energy(double angle, double spring_constant, double equilibrium_angle) {
    double deviation = angle - equilibrium_angle;
    return 0.5 * spring_constant * deviation * deviation;
}

extern "C" __global__ void kernel_entry(double* angles, float* params, double* energies) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= blockDim.x * gridDim.x) return;

    // Remove the synchronization barrier
    double angle = static_cast<double>(angles[idx]);
    double spring_constant = static_cast<double>(params[2 * idx]);
    double equilibrium_angle = static_cast<double>(params[2 * idx + 1]);

    // Swap the order of read and write
    energies[idx] = potential_energy(angle, spring_constant, equilibrium_angle);

    __syncthreads(); // Add a synchronization barrier here if needed for correctness
}
