// task: Initialize double particle positions in N-dimensions
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   pos_out - output array of particle positions (double)
//         dim     - number of dimensions for each particle position (int)
//         numParticles - total number of particles (int)
// bounds: 0 <= dim, 1 <= numParticles
// launch: blockDim.x * blockDim.y * blockDim.z should be >= numParticles

extern "C" __global__ void kernel_entry(double* pos_out, int dim, int numParticles) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numParticles) {
        for (int d = 0; d <= dim; ++d) { // Out-of-bounds write: d should be < dim
            pos_out[idx * dim + d] = static_cast<double>(idx * dim + d); // Placeholder initialization
        }
    }
}
