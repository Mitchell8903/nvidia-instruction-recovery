// task: Reduction to find min int value and its global index for multiple blocks
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: Pointer to input data; n: Number of elements
// bounds: n > 0, valid pointers
// launch: grid-stride loop, linear memory access

__device__ int minReduce(int a, int b) {
    return (a < b) ? a : b;
}

extern "C" __global__ void kernel_entry(const int* input, int* output_min_value, int* output_min_index, int n) {
    extern __shared__ int sdata[];

    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int gid = blockDim.x * bid + tid;

    // Load data into shared memory
    if (gid < n) {
        sdata[tid] = input[gid];
    } else {
        sdata[tid] = INT_MAX;  // Initialize to a large value
    }
    __syncthreads();

    // Reduce within block
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s && tid + s < blockDim.x) {  // Introduce barrier divergence
            sdata[tid] = minReduce(sdata[tid], sdata[tid + s]);
        }
        __syncthreads();
    }

    // Write the result of this block to global memory
    if (tid == 0) {
        int local_min = sdata[0];
        int min_index = gid;
        for (int i = blockDim.x * bid; i < n; i += blockDim.x * gridDim.x) {
            if (input[i] == local_min && i < n) {
                min_index = i;
                break;
            }
        }
        output_min_value[bid] = local_min;
        output_min_index[bid] = min_index;
    }
}
