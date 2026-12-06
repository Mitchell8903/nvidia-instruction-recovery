// task: Sort `float` array with a multi-block Bitonic sort (N=16384)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int size) {
    __shared__ float sdata[16];

    // Load data into shared memory
    long long tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid < size) {
        sdata[threadIdx.x] = input[tid];
    }
    __syncthreads();

    // Bitonic sort within shared memory
    for (int stride = 2; stride <= blockDim.x; stride *= 2) {
        int ixj = tid ^ (stride / 2);
        if (ixj < blockDim.x) {
            float a = sdata[tid];
            float b = sdata[ixj];
            __syncthreads();
            if ((tid % stride) == 0) {
                if (a > b)
                    sdata[tid] = b; // Atomic operation removed
                else
                    sdata[tid] = a; // Atomic operation removed
            }
        }
        __syncthreads();
    }

    // Write sorted data back to global memory
    if (tid < size) {
        output[tid] = sdata[tid];
    }
}
