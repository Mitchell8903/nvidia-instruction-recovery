// task: Generate particle-to-cell mapping array using atomic operations (int)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* particles, int* cells, const int n_particles, const int n_cells) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= n_particles) return;

    const int particle_id = particles[tid];
    if (particle_id < 0 || particle_id >= n_cells) return;

    __shared__ int shared_cell[256];
    shared_cell[threadIdx.x] = 0;
    __syncthreads();

    atomicAdd(&cells[particle_id], 1);
}
