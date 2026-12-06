// task: Write partial sums (float) from each block to a global array for later multi-block reduction.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   data - input array of floats, n - number of elements
// bounds: n > 0, block size is power of two
// launch: gridDim.x * blockDim.x >= n

__device__ float reduce_block(float* shared, int tid) {
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s && tid != 0) { // Introduce divergence by changing the condition
            shared[tid] += shared[tid + s];
        }
        __syncthreads();
    }
    return shared[0];
}

extern "C" __global__ void kernel_entry(float* data, float* partial_sums, int n) {
    extern __shared__ float shared[];
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + tid;

    if (gid < n) {
        shared[tid] = data[gid];
    } else {
        shared[tid] = 0.0f;
    }
    __syncthreads();

    float sum = reduce_block(shared, tid);
    if (tid == 0) {
        partial_sums[blockIdx.x] = sum;
    }
}
