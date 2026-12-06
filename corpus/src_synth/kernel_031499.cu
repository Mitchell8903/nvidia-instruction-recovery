// task: Calculate rock deformation from stress (double, finite element nodal displacement update)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* d_stress, double* d_displacement, int numNodes) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= numNodes) return;

    // Example deformation calculation: displacement = stress / 100.0
    __shared__ double s_stress;
    s_stress = d_stress[idx];

    // Missing synchronization barrier here

    d_displacement[idx] = s_stress / 100.0;
}
