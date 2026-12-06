// task: Calculate particle four-vector (E, px, py, pz) (double)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   particles: input array of 4-vectors [E, px, py, pz] for each particle
// bounds: particles is a pointer to a double array with at least nParticles * 4 elements
// launch: Each thread calculates the 4-vector for one particle

__device__ void calculateFourVector(double* __restrict__ result, const double* __restrict__ mass, const double* __restrict__ momentum) {
    // Calculate E using relativistic energy formula
    double gamma = sqrt(1.0 + momentum[0] * momentum[0]);
    result[0] = mass[0] * gamma;
    result[1] = gamma * momentum[0];
    result[2] = gamma * momentum[1];
    result[3] = gamma * momentum[2];
}

extern "C" __global__ void kernel_entry(double* output, const double* masses, const double* momenta) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Bounds check
    if (idx >= gridDim.x * blockDim.x || idx < 0) return;

    calculateFourVector(output + idx * 4, masses + idx, momenta + idx);
}
