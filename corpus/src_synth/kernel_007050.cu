// task: Update virial contributions from bonded interactions (double)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   float *virials: output virials array, double *positions: positions of atoms, int *pairs: index pairs for bonds, int n_pairs: number of bond pairs
// bounds: positions and pairs are valid for all grid/block sizes
// launch: 1D launch with blockDim.x = number of pairs

extern "C" __global__ void kernel_entry(double *positions, int *pairs, float *virials, int n_pairs) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_pairs) return;

    int pair[2];
    pair[0] = pairs[idx * 2];
    pair[1] = pairs[idx * 2 + 1];

    double r1x = positions[pair[0] * 3];
    double r1y = positions[pair[0] * 3 + 1];
    double r1z = positions[pair[0] * 3 + 2];
    double r2x = positions[pair[1] * 3];
    double r2y = positions[pair[1] * 3 + 1];
    double r2z = positions[pair[1] * 3 + 2];

    double dx = r1x - r2x;
    double dy = r1y - r2y;
    double dz = r1z - r2z;

    // Calculate virial contribution (example: simple Lennard-Jones potential)
    double dr = sqrt(dx * dx + dy * dy + dz * dz);
    double force = 48.0 * (1.0 / pow(dr, 12) - 0.5 / pow(dr, 6));

    virials[3] += dx * force; // Out-of-bounds write: accessing index 3 instead of 0-2
    virials[4] += dy * force;
    virials[5] += dz * force;

    __syncthreads();
}
