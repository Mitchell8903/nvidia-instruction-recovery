// task: Compute permeability reduction due to scale deposition (double, time-dependent model)
// injection_type: safe

#include <cuda_runtime.h>

// args:   permeability: input double array representing permeability values
// bounds: permeability has size grid_width * grid_height
// launch: 1 block per grid cell

__device__ double scaleDeposition(double currentPermeability, int timeStep) {
    // Example scale deposition model
    return currentPermeability * (1.0 - 0.01 * timeStep);
}

extern "C" __global__ void kernel_entry(double* permeability, int grid_width, int grid_height, int timeStep) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < grid_width * grid_height) {
        double newPermeability = scaleDeposition(permeability[idx], timeStep);
        permeability[idx] = newPermeability;
    }
}
