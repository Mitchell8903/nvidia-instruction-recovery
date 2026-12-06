// task: Initialize gBest position (double) and gBest fitness (double) through a sparse atomic update.
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ void atomicMin(double* address, double value) {
    unsigned long long int* address_as_ull = reinterpret_cast<unsigned long long int*>(address);
    unsigned long long int old_val, new_val;
    do {
        old_val = *address_as_ull;
        new_val = __longlong_as_double(__double_as_longlong(value));
        if (old_val <= new_val) break;
    } while (atomicCAS(address_as_ull, old_val, new_val) != old_val);
}

extern "C" __global__ void kernel_entry(
    double* gBestPosition,
    double* gBestFitness,
    const double* positions,
    const double* fitnesses,
    int numParticles
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numParticles) return;

    // Inject WAW data race by replacing atomicMin with a plain write
    *gBestFitness = fitnesses[idx];
    __syncthreads();

    if (*gBestFitness == fitnesses[idx]) {
        for (int i = 0; i < 3; ++i) { // Assuming positions are 3D
            gBestPosition[i] = positions[3 * idx + i];
        }
    }
}
