// task: Sum per-atom kinetic energies to total kinetic energy (double reduction).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   kinetic_energies: input array of double values representing kinetic energies per atom
// bounds: kinetic_energies is a valid pointer and has at least 'n' elements
// launch: n must be a power of 2 for optimal performance

extern "C" __global__ void kernel_entry(double* kinetic_energies, double* total_kinetic_energy) {
    extern __shared__ double s_data[];

    const int tid = threadIdx.x;
    const int bid = blockIdx.x * blockDim.x;
    const int n = blockDim.x << 1;

    if (bid + tid < gridDim.x * blockDim.x) {
        s_data[tid] = kinetic_energies[bid * blockDim.x + tid];
        __syncthreads();

        for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
            if (tid < stride) {
                s_data[tid] += s_data[tid + stride];
            }
            __syncthreads();
        }

        if (tid == 0) {
            kinetic_energies[bid * blockDim.x] = s_data[0];
        }
    }

    // Inject divergent_thread vulnerability
    if (tid % 2 == 0) {
        __syncthreads();  // Only even-indexed threads synchronize here
    }

    __syncthreads();

    if (tid == 0 && bid < gridDim.x - 1) {
        kinetic_energies[bid * blockDim.x] += kinetic_energies[(bid + 1) * blockDim.x];
    }

    __syncthreads();

    if (tid == 0) {
        total_kinetic_energy[0] = kinetic_energies[0];
    }
}
