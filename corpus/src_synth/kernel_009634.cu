// task: Calculate average mass for theoretical peptides with PTMs (double, batched)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* masses, double* ptms, int* counts, double* avg_masses, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    double mass = 0.0;
    for (int i = 0; i < counts[idx]; ++i) {
        mass += masses[i] + ptms[i];
    }
    avg_masses[idx] = mass / counts[idx];
}
