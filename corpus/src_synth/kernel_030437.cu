// task: PIC particle sorting by grid cell ID (radix sort, int)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   particles: pointer to array of particle indices, cell_ids: pointer to array of cell IDs
// bounds: particles is not NULL, cell_ids is not NULL, particles has at least grid_size elements
// launch: grid_size * block_size must be a multiple of 256
extern "C" __global__ void kernel_entry(int* particles, int* cell_ids, int grid_size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= grid_size) {  // Change to allow out-of-bounds access
        const int particle_id = particles[idx];
        const int cell_id = cell_ids[particle_id];  // Read index shifted by +1
        // Perform sorting logic here
    }
}
