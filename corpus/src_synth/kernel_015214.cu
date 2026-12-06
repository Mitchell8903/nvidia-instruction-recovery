// task: Sort `int` particle indices by Z-order curve using `radix sort` passes.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   particles: input array of particle indices, z_coords: input array of Z-coordinates, sorted_indices: output array for sorted indices, N: number of particles
// bounds: particles and z_coords must be at least N elements long. sorted_indices must have space for N elements.
// launch: 1D grid with threads equal to the number of particles

extern "C" __global__ void kernel_entry(int* particles, float* z_coords, int* sorted_indices, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= N) return;

    // Perform Z-order curve sorting
    int particle_idx = particles[idx];
    float z_coord = z_coords[particle_idx];

    // Dummy sort implementation for demonstration
    sorted_indices[idx] = particle_idx;  // Replace with actual radix sort logic

    __syncthreads();
    sorted_indices[idx + 1] = idx;  // Out-of-bounds write
}
