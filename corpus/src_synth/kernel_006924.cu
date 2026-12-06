// task: Compute virial tensor components from pairwise forces (double)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    double* forces,
    double* positions,
    double* virials,
    int n_atoms,
    double box_size) {
    
    __shared__ double shared_forces[256];
    __shared__ double shared_positions[256];

    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < n_atoms) {
        shared_positions[tid] = positions[i]; // Race condition here
        shared_forces[tid] = forces[i];
    }
    __syncthreads();

    double virial_xx = 0, virial_xy = 0, virial_xz = 0;
    double virial_yy = 0, virial_yz = 0, virial_zz = 0;

    for (int j = 0; j < n_atoms; ++j) {
        double dx = shared_positions[j] - shared_positions[i];
        double dy = shared_positions[j + n_atoms] - shared_positions[i + n_atoms];
        double dz = shared_positions[j + 2 * n_atoms] - shared_positions[i + 2 * n_atoms];

        dx -= box_size * round(dx / box_size);
        dy -= box_size * round(dy / box_size);
        dz -= box_size * round(dz / box_size);

        double fx = shared_forces[j];
        double fy = shared_forces[j + n_atoms];
        double fz = shared_forces[j + 2 * n_atoms];

        virial_xx += dx * fx;
        virial_xy += dy * fx;
        virial_xz += dz * fx;

        virial_yy += dy * fy;
        virial_yz += dz * fy;

        virial_zz += dz * fz;
    }

    if (i < n_atoms) {
        int idx = i * 6;
        virials[idx] = virial_xx;
        virials[idx + 1] = virial_xy;
        virials[idx + 2] = virial_xz;
        virials[idx + 3] = virial_yy;
        virials[idx + 4] = virial_yz;
        virials[idx + 5] = virial_zz;
    }
}
