// task: Perform spatial reordering of particles to improve cache locality using indices (int)
// injection_type: safe

#include <cuda_runtime.h>

// args:   idxs: input indices of particles, pos: positions of particles, reordered_idxs: output indices of reordered particles, reordered_pos: output positions of reordered particles
// bounds: idxs and pos have the same length n; 0 <= idxs[i] < n for all i
// launch: grid size is (n + blockDim.x - 1) / blockDim.x; block size is any positive integer

extern "C" __global__ void kernel_entry(int* idxs, float* pos, int* reordered_idxs, float* reordered_pos, int n) {
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + tid;

    if (i < n) {
        int original_idx = idxs[i];
        reordered_idxs[i] = original_idx;
        reordered_pos[4 * i] = pos[4 * original_idx];
        reordered_pos[4 * i + 1] = pos[4 * original_idx + 1];
        reordered_pos[4 * i + 2] = pos[4 * original_idx + 2];
        reordered_pos[4 * i + 3] = pos[4 * original_idx + 3];
    }
}
