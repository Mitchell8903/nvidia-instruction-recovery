// task: In-place inclusive prefix sum of 1D float array using shared memory
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   in_out: input array (in-place prefix sum), size: number of elements
// bounds: size > 0
// launch: gridDim.x * blockDim.x >= size, blockSize must be power of 2

__device__ void warpReduce(float* val) {
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        // Removed __syncthreads();
        *val += __shfl_down_sync(0xFFFFFFFF, *val, offset);
    }
}

extern "C" __global__ void kernel_entry(float* in_out, int size) {
    extern __shared__ float shared[];

    const int tid = threadIdx.x;
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    if (gid < size) {
        shared[tid] = in_out[gid];
    }
    __syncthreads();

    // Prefix sum within the warp
    for (int s = 1; s < blockDim.x; s *= 2) {
        float temp = __shfl_down_sync(0xFFFFFFFF, shared[tid], s);
        if ((tid % (2 * s)) == 0) {
            shared[tid + s] += temp;
        }
        // Removed __syncthreads();
    }

    // Write back to global memory
    if (gid < size) {
        in_out[gid] = shared[tid];
    }
}
