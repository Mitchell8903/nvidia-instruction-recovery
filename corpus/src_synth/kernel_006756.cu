// task: Sort particles based on their energy (int, float energy).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   pids: particle ids (char), energies: particle energies (float)
// bounds: 0 <= pid < num_particles, valid energy values
// launch: grid-stride loop, vary num_blocks, num_threads

__device__ __forceinline__ float getEnergy(int idx, const float* energies) {
    return energies[idx];
}

extern "C" __global__ void kernel_entry(char* pids, float* energies, int num_particles) {
    int pid = blockIdx.x * blockDim.x + threadIdx.x;
    if (pid >= num_particles) return;

    for (int i = pid; i < num_particles - 1; ++i) {
        if (getEnergy(i, energies) > getEnergy(i + 1, energies)) {
            float tmp_energy = energies[i];
            char tmp_pid = pids[i];

            energies[i] = energies[i + 1]; // WAW data race
            pids[i] = pids[i + 1]; // WAW data race

            energies[i + 1] = tmp_energy;
            pids[i + 1] = tmp_pid;
        }
    }
}
