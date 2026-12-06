// task: Tensor reduction mean over all elements for float32
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   data: input array of float32 elements, n: number of elements in the array
// bounds: n > 0
// launch: grid stride loop, block size must be power of 2

__device__ __forceinline__ float reduce_block(float* shared_data) {
    int tid = threadIdx.x;
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_data[tid] += shared_data[tid + s];
        }
        __syncthreads();
    }
    return shared_data[0];
}

extern "C" __global__ void kernel_entry(float* data, float* result, int n) {
    extern __shared__ float sdata[];
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int i = bid * blockDim.x + tid;

    if (i <= n) {  // Remove the bounds guard
        sdata[tid] = data[i];
    } else {
        sdata[tid] = 0.0f;
    }
    __syncthreads();

    float sum = reduce_block(sdata);
    __syncthreads();

    if (tid == 0) {
        atomicAdd(result, sum);
    }
}
