// task: Compute neighbor list for a specific particle type only (int)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* particles, int* neighbor_list, int num_particles, int particle_type) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_particles) return;

    if (particles[idx] == particle_type) {
        // Assuming each particle type has at most 10 neighbors
        int start_index = idx * 10;
        for (int i = 0; i <= 10; ++i) { // Change from < 10 to <= 10
            neighbor_list[start_index + i] = idx + i; // Example: Neighbors are the next 10 particles
        }
    }
}
