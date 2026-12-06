// task: Copy best ant's path to global best path array (int).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   best_path - output array for the best path
// bounds: grid size is equal to the number of ants, block size matches grid size
// launch: 1D grid and block with same size as number of ants

__device__ __forceinline__ void copyPath(int* best_path, const int* ant_paths, int idx) {
    // Removed bounds check to introduce OOB read vulnerability
    best_path[idx] = ant_paths[idx];
}

extern "C" __global__ void kernel_entry(int* best_path, const int* ant_paths) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    copyPath(best_path, ant_paths, idx);
}
