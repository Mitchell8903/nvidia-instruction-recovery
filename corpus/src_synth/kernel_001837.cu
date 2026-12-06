// task: Compute and apply a prefix sum on a tensor for float32 (inclusive)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ void inclusive_prefix_sum(float *data, int n) {
    __shared__ float s_data[1024];
    
    // Load data into shared memory
    int tid = threadIdx.x;
    if (tid < n) {
        s_data[tid] = data[tid];
    }
    __syncthreads();

    // Compute prefix sum in shared memory
    for (int s = 1; s < blockDim.x; s *= 2) {
        if (tid >= s) {
            s_data[tid] += s_data[tid - s];
        }
        __syncthreads();
    }

    // Write result back to global memory
    if (tid < n) {
        data[tid + 1] = s_data[tid];  // Vulnerable write: out of bounds
    }
}

extern "C" __global__ void kernel_entry(float *data, int n) {
    inclusive_prefix_sum(data, n);
}
