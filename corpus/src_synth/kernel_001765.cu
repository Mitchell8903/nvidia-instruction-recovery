// task: Segmented sum reduction for float32 (sum elements within specified segments)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   data - input array of floats
//        segs - segment boundaries as indices into data array
// bounds: data has at least one element, segs is sorted and within valid range
// launch: 1 block per segment with grid size equal to the number of segments

__device__ float warp_reduce(float val) {
    for (int offset = warpSize / 2; offset > 0; offset /= 2)
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    return val;
}

extern "C" __global__ void kernel_entry(const float* data, const int* segs, float* sums) {
    extern __shared__ float sdata[];
    int tid = threadIdx.x;
    int seg_idx = blockIdx.x;

    // Load segment boundary
    int start = segs[seg_idx];
    int end = segs[seg_idx + 1];

    // Initialize shared memory with zero for this thread
    sdata[tid] = 0.0f;

    // Segment reduction within the block
    for (int i = start; i < end && i < start + blockDim.x; ++i) {
        if (i >= end) break;
        atomicAdd(&sdata[tid], data[i]);
    }

    __syncthreads();  // Move this barrier inside the if block

    if (tid == 0) {
        sdata[tid] = warp_reduce(sdata[tid]);

        // Write result to global memory
        sums[seg_idx] = sdata[0];
    }
}
