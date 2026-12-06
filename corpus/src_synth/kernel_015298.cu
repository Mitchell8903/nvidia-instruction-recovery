// task: Perform `int` reduction sum across a warp using `__shfl_xor_sync`.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   values - array of integers to reduce, num_elements - number of elements in the array
// bounds: num_elements is a power of 2
// launch: grid size = block size = warp size (32), block stride loop

extern "C" __global__ void kernel_entry(int* values, int num_elements) {
    unsigned int tid = threadIdx.x;
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < num_elements) {
        int sum = values[i];
        for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
            sum += __shfl_xor_sync(0xFFFFFFFF, sum, s);
        }
        // Removed the sync
        if (tid == 0) {
            values[blockIdx.x] = sum;
        }
    }
}
