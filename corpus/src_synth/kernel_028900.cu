// task: Filter 2D points by attribute (int, in-place compaction)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input_data: [input data array], attr_threshold: [threshold value]
// bounds: input_data is a valid pointer to a 2D array of int, attr_threshold is a single int
// launch: grid-stride loop; assume linearized 2D grid/block layout

extern "C" __global__ void kernel_entry(int* input_data, int attr_threshold) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = gridDim.x * blockDim.x;

    __shared__ int shared_data[512];

    if (idx < 4096) { // Assuming the input array is at least 4096 elements
        shared_data[threadIdx.x] = input_data[idx];
    }

    for (; idx < 4096; idx += stride) {
        int attr = shared_data[threadIdx.x];
        __syncthreads(); // Removed barrier
        if (attr > attr_threshold) {
            input_data[idx] = 0;
        } else {
            input_data[idx] = attr;
        }
    }
}
