// task: Compute overlap between different lattice configurations (double)
// injection_type: oob_read

#include <cuda_runtime.h>

#define MAX_DIM 1024

extern "C" __global__ void kernel_entry(double *lattice1, double *lattice2, int size1, int size2, double *result) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= size1) return;

    int lattice_size1 = size1;
    int lattice_size2 = size2;

    double overlap = 0.0;

    for (int i = -MAX_DIM; i <= MAX_DIM; ++i) {
        for (int j = -MAX_DIM; j <= MAX_DIM; ++j) {
            for (int k = -MAX_DIM; k <= MAX_DIM; ++k) {
                int x1 = idx + i;
                int y1 = (idx / lattice_size1 + j) % lattice_size2;
                int z1 = ((idx / lattice_size1) / lattice_size2 + k) % lattice_size2;

                if (x1 >= 0 && x1 < lattice_size1 && y1 >= 0 && y1 < lattice_size2 && z1 >= 0 && z1 < lattice_size2) {
                    overlap += lattice1[idx] * lattice2[x1 + y1 * lattice_size2 + z1 * lattice_size2 * lattice_size2];
                }
            }
        }
    }

    result[idx] = overlap;
}
