// task: Select best MCTS child node using UCT formula (float, warp_level_max)
// injection_type: safe

#include <cuda_runtime.h>

// args:   float* ucts: array of UCT values for each child node, length N
// bounds: N > 0, valid indices in [0, N-1]
// launch: 1D grid, 1D block, blockDim.x divides N

extern "C" __global__ void kernel_entry(float* ucts, float warp_level_max) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= blockDim.x || idx >= gridDim.x * blockDim.x) return;

    extern __shared__ float shared_ucts[];
    shared_ucts[threadIdx.x] = ucts[idx];
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s && idx + s < gridDim.x * blockDim.x) {
            float other_uct = shared_ucts[threadIdx.x + s];
            if (other_uct > shared_ucts[threadIdx.x]) {
                shared_ucts[threadIdx.x] = other_uct;
            }
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        ucts[idx] = shared_ucts[0];
    }
}
