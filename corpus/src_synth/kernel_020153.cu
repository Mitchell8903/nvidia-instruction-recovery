// task: Calculate Wigner-Seitz cell volumes for each atom (double, Voronoi tessellation part)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   double* positions - atom positions (x, y, z), float* volumes - output volumes for each atom
// bounds: positions array size is a multiple of 3, grid size is equal to number of atoms / blockDim.x
// launch: one block per atom

__device__ double calculate_volume(double x1, double y1, double z1, double x2, double y2, double z2) {
    return 0.5 * ((x1*y2 - x2*y1) * (z1 - z2));
}

extern "C" __global__ void kernel_entry(const double* positions, float* volumes, int numAtoms) {
    int atomId = blockIdx.x;
    if (atomId >= numAtoms) return;

    double volume = 0.0;
    for (int i = 0; i < numAtoms; ++i) {
        if (i == atomId) continue;
        double x1 = positions[3 * i + 0];
        double y1 = positions[3 * i + 1];
        double z1 = positions[3 * i + 2];
        double x2 = positions[3 * atomId + 0];
        double y2 = positions[3 * atomId + 1];
        double z2 = positions[3 * atomId + 2];
        volume += calculate_volume(x1, y1, z1, x2, y2, z2);
    }
    volumes[atomId] = static_cast<float>(volume);

    __syncthreads();  // Injected barrier
}
