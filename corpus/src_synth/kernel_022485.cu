// task: Parallel 2-opt swaps for a batch of ant paths (int).
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* paths, int* path_lengths, int* swaps, int num_paths) {
    const int path_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (path_id >= num_paths) return;

    const int length = path_lengths[path_id];
    if (length < 4) return; // Need at least 4 nodes to perform a 2-opt swap

    const int start_idx = path_id * length;
    for (int i = 0; i <= length - 3; ++i) { // Change '<' to '<='
        for (int j = i + 2; j < length; ++j) { // Change '<' to '<='
            swaps[path_id] = start_idx + i;
            swaps[path_id + num_paths] = start_idx + j;
            __syncthreads();
        }
    }
}
