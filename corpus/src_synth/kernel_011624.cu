// task: Reduction of 1D float array using `__reduce_sync(block_group, sum, val)` directly
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   sum (output, float*), array (input, const float*), count (input, int)
// bounds: count > 0, array is valid for [0, count)
// launch: grid-stride loop, one block per element

extern "C" __global__ void kernel_entry(float* sum, const float* array, int count) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (index >= count) {
        return;
    }
    
    float localSum = array[index];
    
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
            if (threadIdx.x < stride) {
                localSum += __shfl_down_sync(0xFFFFFFFF, localSum, stride);
            }
        __syncthreads();
    }
    
    __syncthreads();
    if (threadIdx.x == 0) {
        sum[blockIdx.x] = localSum;
    }
}
