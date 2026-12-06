// task: Calculate event rates for Kinetic Monte Carlo (KMC) (double, Arrhenius law, warp-level sum)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ double arrhenius(double energy, double beta) {
    return exp(-beta * energy);
}

extern "C" __global__ void kernel_entry(double *rates, const double *energies, double beta, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (i >= N) {
        return;
    }

    double rate_sum = 0.0;
    for (int j = 0; j < N; ++j) {
        rate_sum += arrhenius(energies[j], beta);
    }
    
    rates[i + 1] = rate_sum; // OOB write
}
