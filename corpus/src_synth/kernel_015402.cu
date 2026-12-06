// task: Compute `float` Debye length from plasma parameters.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   z: charge of ions (int)
// bounds: z >= 1
// launch: grid-stride loop over cells, each thread computes one cell

__device__ float debye_length(float e_permittivity, float temperature, int z) {
    const float boltzmann = 8.61734e-5f; // eV/K
    return sqrt(e_permittivity * temperature / (float(z) * boltzmann));
}

extern "C" __global__ void kernel_entry(float* debye_lengths, int num_cells, float e_permittivity, float temperature, int z) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= num_cells) { // oob read vulnerability
        debye_lengths[idx] = debye_length(e_permittivity, temperature, z);
    }
}
