// task: Generate a list of active voxels for processing (uint, stream compaction)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   uint* input: Input voxel data, out: Output buffer for active voxels, int* count: Number of active voxels
// bounds: input size is gridDim.x * blockDim.x
// launch: 1D grid, 1D block, shared memory not used

extern "C" __global__ void kernel_entry(uint* input, uint* out, int* count) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridDim.x * blockDim.x) {
        if (input[idx] != 0) {
            if (threadIdx.x % 2 == 0) { __syncthreads(); } // Introduce barrier divergence
            out[threadIdx.x] = input[idx];
        }
    }
}
