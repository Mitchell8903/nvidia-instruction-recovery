// task: Build grid cell start/end indices for `double` precision particles (int)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   particles: Pointer to an array of double precision particle positions
// bounds: particles is a valid pointer, num_particles > 0, cell_size > 0
// launch: grid stride loop over particles

__device__ int get_cell_index(double x, double cell_size) {
    return static_cast<int>(x / cell_size);
}

extern "C" __global__ void kernel_entry(const double* particles, int* start_indices, int* end_indices, int num_particles, double cell_size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_particles) return;

    const int cell_index = get_cell_index(particles[idx], cell_size);

    __shared__ int shared_start[1];
    __shared__ int shared_end[1];

    if (threadIdx.x == 0) {
        shared_start[0] = -1;
        shared_end[0] = -1;
    }
    __syncthreads();

    // WAW race introduced here
    if (cell_index != shared_start[0]) {
        start_indices[shared_start[0]] = cell_index;  // Non-atomic write
    }

    if (idx == num_particles - 1 || get_cell_index(particles[idx + 1], cell_size) != cell_index) {
        end_indices[shared_end[0]] = idx;
    }

    __syncthreads();
}
