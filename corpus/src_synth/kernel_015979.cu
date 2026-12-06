// task: Mark grid cells exceeding a predefined precipitation rate threshold (int8).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   precipitation: input grid of precipitation rates, int8_t*
//         threshold: the precipitation rate threshold, int8_t
// bounds: grid size must be a power of 2
// launch: 1D block size must be a power of 2
extern "C" __global__ void kernel_entry(int8_t* precipitation, int8_t threshold) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= gridDim.x * blockDim.x) { // Change "<" to "<=" to introduce OOB read
        precipitation[idx] = precipitation[idx] > threshold ? 1 : 0;
    }
}
