// task: Calculate nuclear repulsion energy E_NN = sum_A<B Z_A Z_B / R_AB, single precision.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   charge_a[] - array of atomic charges (float)
//         coord_x[] - array of x coordinates (float)
//         coord_y[] - array of y coordinates (float)
//         coord_z[] - array of z coordinates (float)
//         num_atoms - number of atoms in the system (int)
// bounds: 0 <= i < num_atoms for charge_a, coord_x, coord_y, and coord_z
// launch: grid stride loop with block size (numAtoms/32 + 1, 1, 1)

extern "C" __global__ void kernel_entry(float* charge_a, float* coord_x, float* coord_y, float* coord_z, int num_atoms) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_atoms) return;

    float energy = 0.0f;
    for (int j = 0; j < num_atoms; ++j) {
        if (j != idx) {
            float dx = coord_x[j] - coord_x[idx];
            float dy = coord_y[j] - coord_y[idx];
            float dz = coord_z[j] - coord_z[idx];
            float r_ab = sqrt(dx * dx + dy * dy + dz * dz);
            energy += charge_a[idx] * charge_a[j] / r_ab;
        }
    }

    if (threadIdx.x < 16) { __syncthreads(); } // Injected barrier divergence
    extern __shared__ float shared_energy[];
    shared_energy[threadIdx.x] = 0.5f * energy; // divide by 2 because each pair is counted twice
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_energy[threadIdx.x] += shared_energy[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        atomicAdd(charge_a + num_atoms, shared_energy[0]);
    }
}
