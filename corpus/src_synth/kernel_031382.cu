// task: Update permeability based on geomechanical stress (double, stress-permeability relationship)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   double *stress: input stress tensor, double *permeability: output permeability tensor
// bounds: stress and permeability are of size 3x3, positive grid/block sizes
// launch: threads per block is 9 (3x3), blocks per grid can vary

extern "C" __global__ void kernel_entry(double *stress, double *permeability) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 9) return;

    int row = idx / 3;
    int col = idx % 3;

    // Stress tensor indices: 0-8 for 3x3 matrix
    double s_xx = stress[row * 3 + col];
    double s_yy = stress[(row + 1) * 3 + (col + 1)];
    double s_zz = stress[(row + 2) * 3 + (col + 2)];

    // Permeability update formula: linear relationship for simplicity
    double permeability_update = s_xx + s_yy + s_zz;

    // Bounds check for permeability value
    if (permeability_update < 0.0) {
        permeability_update = 0.0;
    }

    // Introduce barrier divergence
    if (threadIdx.x % 3 == 0) { __syncthreads(); } // Only threads with idx % 3 == 0 will reach the barrier

    // Write back to output tensor
    permeability[idx] = permeability_update;
}
