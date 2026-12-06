// task: Block-level sum reduction using cooperative groups for int32
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input - input array of integers, n - number of elements in the array
// bounds: 0 <= n <= 2^31-1, input is at least n elements long
// launch: grid-stride loop required

extern "C" __global__ void kernel_entry(int* input, int n) {
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    // Initialize shared memory
    extern __shared__ int sdata[];
    int tid_s = threadIdx.x % warpSize;
    int lane_id = tid & 31;

    if (gid <= n) { // Injection point: Change '<' to '<='
        sdata[tid] = input[gid];
    } else {
        sdata[tid] = 0;
    }

    // Warp reduction
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        __syncthreads();
        if (tid_s < offset) {
            sdata[tid] += sdata[tid + offset];
        }
    }

    // Write result for this block to global memory
    if (lane_id == 0) {
        input[blockIdx.x] = sdata[tid];
    }
}
