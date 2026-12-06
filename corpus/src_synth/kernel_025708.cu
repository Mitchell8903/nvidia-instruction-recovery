// task: Generate uniform ints (min,max) using XORWOW generator per thread.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   minVal: int, maxVal: int
// bounds: grid size must be 1x1x1 or greater
// launch: require 1 block and at least one thread

extern "C" __global__ void kernel_entry(int *output, int minVal, int maxVal) {
    const long long tid = threadIdx.x;
    if (tid >= blockDim.x) return;

    unsigned long long seed = tid;
    for (int i = 0; i < 32; ++i) {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 5;
    }

    int result = (seed % (maxVal - minVal + 1)) + minVal;

    __syncthreads(); // Remove this line to introduce WAR race

    output[tid] = result; // Swap the order of read and write
}
