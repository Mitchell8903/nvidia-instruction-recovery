// task: Reduction of float array with cache-aware blocked memory access
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   arr (input array), n (number of elements)
// bounds: n is positive, arr is at least n floats
// launch: gridDim.x * blockDim.x == n

__device__ float reduce_block(float* shared, int tid) {
    if (tid < 16) {
        shared[tid] = __shfl_down_sync(0xFFFFFFFF, shared[tid], tid);
        for (int s = 8; s > 0; s >>= 1) {
            shared[tid] += __shfl_down_sync(0xFFFFFFFF, shared[tid - s], s);
        }
    }
    return shared[0];
}

extern "C" __global__ void kernel_entry(float* arr, float* output, int n) {
    extern __shared__ float sdata[];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < n) {
        sdata[tid] = arr[i];
    } else {
        sdata[tid] = 0.0f;
    }
    __syncthreads();

    sdata[tid] = reduce_block(sdata, tid);
    if (tid == 0) { // Divergent thread
        __syncthreads(); // Barrier divergence
    }

    if (tid == 0) {
        atomicAdd(output, sdata[0]);
    }
}
