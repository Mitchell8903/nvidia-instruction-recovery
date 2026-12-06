// task: Element-wise multiplication with scalar (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   data - input array of floats
// bounds: data size must be a multiple of block size
// launch: gridDim.x * blockDim.x = data size

extern "C" __global__ void kernel_entry(float* data, float scalar) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < blockDim.x * gridDim.x) {
        // Injected WAW data race vulnerability
        data[0] *= scalar;  // Removed the conditional guard and replaced with a non-atomic write
    }
}
