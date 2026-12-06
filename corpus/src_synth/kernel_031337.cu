// task: Inject water at constant rate (double, add source term to mass balance)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   double dt - time step size
// bounds: grid size is positive
// launch: block size must be 1x1x1
extern "C" __global__ void kernel_entry(double *mass, const double dt) {
    int idx = blockIdx.x;
    if (idx < blockDim.x || idx >= gridDim.x) return;

    __syncthreads();

    // Bounds check for global memory access
    if (idx >= 0 && idx < blockDim.x) {
        mass[idx] = dt * 1.0; // WAW race: multiple threads write to the same address without coordination
    }

    __syncthreads();
}
