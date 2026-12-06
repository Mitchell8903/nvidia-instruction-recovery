// task: Apply gauge transformation to fermion fields (double)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double *fermion_fields, double *gauge_transformations, int grid_size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= grid_size) return;

    // Apply gauge transformation without atomicity
    fermion_fields[idx] *= gauge_transformations[idx];
}
