// task: Update `double` population count for an epidemic model region based on infection/recovery events
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* population, double* infections, double* recoveries, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(N)) return;

    // Bounds check
    if (idx < 0 || idx >= N) return;

    // Update population count
    __shared__ double shared_pop[256];
    shared_pop[threadIdx.x] = population[idx];
    __syncthreads();

    double local_population = shared_pop[threadIdx.x];
    local_population += infections[idx];
    local_population -= recoveries[idx];

    // Write back to global memory
    population[idx] = local_population;
}
