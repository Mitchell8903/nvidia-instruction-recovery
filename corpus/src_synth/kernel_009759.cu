// task: Compute the maximum intensity of all b-ions for a peptide (float, `__shfl_down_sync`)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   i_b_ions: input array of b-ions intensities
// bounds: i_b_ions is at least as large as the total number of b-ions in a peptide
// launch: grid-stride loop over all b-ions

__device__ float max_reduce(float val, int mask) {
    for (int s = 1; s < warpSize; s *= 2) {
        val = __shfl_down_sync(mask, val, s);
    }
    return val;
}

extern "C" __global__ void kernel_entry(const float* i_b_ions, float* o_max_intensity, int num_b_ions) {
    int global_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_id >= num_b_ions) return;

    float local_max = i_b_ions[global_id];
    __syncthreads();

    local_max = max_reduce(local_max, 0xFFFFFFFF);

    if (threadIdx.x == 0) {
        o_max_intensity[blockIdx.x] = local_max; // Out-of-bounds write here
    }
}
