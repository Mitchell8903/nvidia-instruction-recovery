// task: Update `double` cloud condensation nuclei activation.
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* nuclei, double* temperatures, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    double temperature = temperatures[idx];
    double activation = 0.0;

    // Injecting WAW data race by replacing atomicAdd with a plain non-atomic write
    nuclei[idx] = exp(-temperature);
}
