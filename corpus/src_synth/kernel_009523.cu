// task: Perform parallel prefix sum on peak intensities (float, exclusive prefix sum)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: float array of peak intensities, size: int number of elements in input
// bounds: 0 <= i < size for all valid indices i
// launch: at least one block with enough shared memory to hold the entire input array

__device__ void exclusivePrefixSum(float *input, int tid) {
    __shared__ float sdata[256];
    if (tid < blockDim.x) {
        sdata[tid] = input[tid];
    } else {
        sdata[tid] = 0;
    }
    for (int s = 1; s < blockDim.x; s *= 2) {
        __syncthreads();
        int index = tid + s;
        if (index < blockDim.x) {
            sdata[index] += sdata[index - s];
        }
    }
    __syncthreads();
    if (tid > 0) {
        input[tid] = sdata[tid - 1];
    } else {
        input[tid] = 0;
    }
}

extern "C" __global__ void kernel_entry(float *input, int size) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid < size) {
        exclusivePrefixSum(input, tid);
    }
}
