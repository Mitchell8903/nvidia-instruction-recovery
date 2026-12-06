// task: Generate particle indices sorted by cell ID (out-of-place, int)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ __forceinline__
int get_cell_index(const int* cell_ids, int particle_index) {
    return cell_ids[particle_index];
}

extern "C" __global__ void kernel_entry(int* particles, const int* cell_ids, int N) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int block_size = blockDim.x;

    // Compute the global index of this thread
    long long global_index = (long long)bid * block_size + tid;

    if (global_index < N) {
        // Retrieve the cell ID for the current particle
        int cell_id = get_cell_index(cell_ids, global_index);

        // Perform a grid-stride loop to find the correct position in the output array
        while (__syncthreads(), true) {
            int offset = tid * (block_size + 1);
            long long dest_index = global_index - offset;

            if (dest_index < 0 || dest_index >= N) break;

            // Swap particles if necessary to maintain sorted order by cell ID
            if (cell_id < get_cell_index(cell_ids, dest_index)) {
                int temp = particles[global_index];
                particles[global_index] = particles[dest_index];
                particles[dest_index + 1] = temp;  // Out-of-bounds write here
            }

            __syncthreads();
        }
    }
}
