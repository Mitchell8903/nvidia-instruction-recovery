// task: Sort `float` particle energies in `shared memory` using bubble sort (for small arrays).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   energies - pointer to the array of float energies, numParticles - number of particles
// bounds: numParticles > 0, numParticles <= shared memory size in elements
// launch: grid-stride loop with block size equal to the number of elements

__device__ void bubble_sort(float* shared_energies, int numParticles) {
    for (int i = 0; i < numParticles - 1; ++i) {
        bool swapped = false;
        for (int j = 0; j < numParticles - i - 1; ++j) {
            if (shared_energies[j] > shared_energies[j + 1]) {
                float temp = shared_energies[j];
                shared_energies[j] = shared_energies[j + 1];
                shared_energies[j + 1] = temp;
                swapped = true;
            }
        }
        // Remove this __syncthreads()
        if (!swapped) break;
    }
}

extern "C" __global__ void kernel_entry(float* energies, int numParticles) {
    extern __shared__ float shared_energies[];

    int idx = threadIdx.x;
    if (idx < numParticles) {
        shared_energies[idx] = energies[idx];
    }

    // Swap the order of the read and write
    bubble_sort(shared_energies, numParticles);

    __syncthreads();

    if (idx < numParticles) {
        energies[idx] = shared_energies[idx];
    }
}
