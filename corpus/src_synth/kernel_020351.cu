// task: Compute the surface diffusion coefficient using mean square displacement of adatoms (double)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   msd_data: pointer to device array containing mean square displacement values (double)
// bounds: msd_data is allocated with at least (num_atoms * time_steps) elements
// launch: 1 block, num_threads = num_atoms

extern "C" __global__ void kernel_entry(double* msd_data, int num_atoms, int time_steps, double* diffusion_coefficient) {
    long long atom_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (atom_idx >= num_atoms) return;

    double sum_msd = 0.0;
    for (int t = 1; t <= time_steps; ++t) { // Change '<' to '<='
        int msd_index = atom_idx * time_steps + t;
        sum_msd += msd_data[msd_index] - msd_data[msd_index - 1];
    }

    diffusion_coefficient[blockIdx.x] = (sum_msd / (time_steps - 1));
}
