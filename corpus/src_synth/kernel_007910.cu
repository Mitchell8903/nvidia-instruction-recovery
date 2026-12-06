// task: Calculate `float` boundary forces with `double` precision boundary positions
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   float* forces - output array of boundary forces
//         double* positions - input array of boundary positions
//         int numPoints - number of points
// bounds: numPoints > 0, positions are valid doubles
// launch: (numPoints + 255) / 256
extern "C" __global__ void kernel_entry(float* forces, double* positions, int numPoints) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numPoints) return;

    double pos = positions[idx];
    double force = static_cast<double>(pos * pos); // Example boundary force calculation

    __syncthreads();

    forces[idx] = static_cast<float>(force);
}
