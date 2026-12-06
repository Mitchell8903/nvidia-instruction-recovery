// task: Generate normal float numbers (Box-Muller) with warp-level __shfl_sync for pair sharing.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   seed: initial random seed, out: output array of normal floats
// bounds: seed > 0, out size is multiple of 2 (pairs)
// launch: grid stride loop with warp sharing for pairs

extern "C" __global__ void kernel_entry(unsigned int *seed, float *out) {
    unsigned int tid = threadIdx.x;
    unsigned int bid = blockIdx.x;
    unsigned int gid = bid * blockDim.x + tid;

    // Warp-level shuffle for seed sharing
    if (tid % 2 == 0) {
        out[gid] = __shfl_sync(0xFFFFFFFF, seed[tid], 1);
    } else {
        out[gid - 1] = out[gid];
    }

    // Generate Box-Muller transform
    float u1 = out[gid * 2];
    float u2 = out[gid * 2 + 1];
    float r = sqrtf(-2.0f * logf(u1));
    float theta = 2.0f * M_PI * u2;
    out[gid] = r * cosf(theta);
    out[gid + gridDim.x * blockDim.x + 1] = r * sinf(theta); // OOB write here
}
