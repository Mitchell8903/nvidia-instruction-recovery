// task: Update a velocity buffer with forces from a quantum chemistry calculation, double precision.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   vel_ptr - pointer to the velocity buffer
//         force_ptr - pointer to the force buffer
//         num_atoms - number of atoms in the system
// bounds: num_atoms > 0
// launch: blocks per grid >= num_atoms / threads_per_block

extern "C" __global__ void kernel_entry(double* vel_ptr, const double* force_ptr, int num_atoms) {
    long long atom_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (atom_idx < num_atoms) {
        // WAR data race vulnerability introduced here
        vel_ptr[3 * atom_idx + 0] += force_ptr[3 * atom_idx + 0];
        __syncthreads(); // Remove this barrier to introduce the race
        vel_ptr[3 * atom_idx + 1] += force_ptr[3 * atom_idx + 1];
        vel_ptr[3 * atom_idx + 2] += force_ptr[3 * atom_idx + 2];
    }
}
