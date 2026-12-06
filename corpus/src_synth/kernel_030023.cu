// task: Perform 2D edge flip operation for float coordinates
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   in: input array of floats, size is width * height
// bounds: width and height must be positive integers
// launch: gridDim.x = ceil(width / blockDim.x), gridDim.y = ceil(height / blockDim.y)
extern "C" __global__ void kernel_entry(float* in, int width, int height) {
    const long long idx = blockIdx.y * (long long)blockDim.y * width + blockIdx.x * (long long)blockDim.x + threadIdx.y * width + threadIdx.x;

    if (idx < width * height) {
        float val = in[idx];

        // Perform edge flip operation
        if (threadIdx.x == 0 || threadIdx.x == blockDim.x - 1) {
            in[idx] = -val;
        }

        // Introduce out-of-bounds write vulnerability
        if (idx < width * height - 1) {
            in[idx + 1] = val; // Shifted write index by +1
        }
    }
}
