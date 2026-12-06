// task: Raster 3x3 Max filter (int, shared memory)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: input array of int values, size: number of elements in input
// bounds: size is a multiple of block size, size > 0
// launch: gridDim.x * blockDim.x >= size

__device__ int max3x3(int* input, int index) {
    int max_val = -2147483648; // smallest possible int value
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            long long idx = index + i * blockDim.x + j;
            if (idx >= 0 && idx < gridDim.x * blockDim.x) {
                max_val = max(max_val, input[idx]);
            }
        }
    }
    return max_val;
}

extern "C" __global__ void kernel_entry(int* input, int* output, int size) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= size) {
        return; // bounds check
    }

    int result = max3x3(input, index);
    __syncthreads(); // remove this to introduce the race
    output[index] = result;
}
