// task: Calculate the mass of a charge-reduced protein (double, mass/charge + z*mass_electron)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   double *masses - output array for masses, int n - number of elements
// bounds: n > 0, masses is allocated and accessible by all threads
// launch: grid-stride loop over n, block size up to 128

__device__ double mass_electron = 9.1093837e-31;

extern "C" __global__ void kernel_entry(double *masses, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        // Removed the syncthreads() here to introduce WAR race
        double charge_reduced_mass = masses[idx];
        double z = 1.0; // Assuming all charges are 1 for simplicity
        masses[idx] = charge_reduced_mass + z * mass_electron;
    }
}
