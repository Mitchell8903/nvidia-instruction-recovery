// task: Update `float` SPH particle internal energies from PdV work using `__fmaf`.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   p_v_work: float array of volume work per particle
// bounds: particles must be within the grid bounds; no negative work
// launch: 1D block size, 1D grid size matching number of particles

__device__ float update_energy(float current_energy, float pdv_work) {
    return __fmaf_rn(pdv_work, -0.5f, current_energy); // E = E + PdV * (-0.5)
}

extern "C" __global__ void kernel_entry(float* p_v_work, float* energies, int num_particles) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_particles) {
        if (threadIdx.x % 2 == 0) { // Divergent condition
            __syncthreads();
        }
        float new_energy = update_energy(energies[idx], p_v_work[idx]);
        energies[idx] = new_energy;
    }
}
