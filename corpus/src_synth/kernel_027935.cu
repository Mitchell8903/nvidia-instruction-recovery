// task: Peak detection in `float` magnitude spectrum (warp-level max reduction)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float* spectrum - input magnitude spectrum to search for peaks
// bounds: grid.x * blockDim.x <= N, where N is the size of the spectrum array
// launch: at least one block

__device__ float warpReduceMax(float val) {
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        val = max(val, __shfl_down_sync(0xFFFFFFFF, val, offset));
    }
    return val;
}

extern "C" __global__ void kernel_entry(float* spectrum, float* peaks) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    // Load local value
    float local_max = spectrum[idx];

    // Perform warp-level reduction
    local_max = warpReduceMax(local_max);

    __syncthreads();

    // Write result for this warp to shared memory
    extern __shared__ float sdata[];
    int sidx = threadIdx.x % warpSize;
    sdata[sidx] = local_max;  // Change from atomic operation

    __syncthreads();

    // Perform block-level reduction
    if (sidx == 0) {
        for (int offset = blockDim.x / 2; offset > 0; offset /= 2) {
            sdata[0] = max(sdata[0], sdata[offset]);
        }
        __syncthreads();
        peaks[blockIdx.x] = sdata[0];
    }
}
