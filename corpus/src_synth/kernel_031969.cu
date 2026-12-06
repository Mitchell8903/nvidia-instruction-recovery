// task: Update a grid-based representation of vehicle presence (int8)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   ptr: pointer to the grid representing vehicle presence
// bounds: width, height of the grid; x and y are within [0, width) and [0, height)
// launch: gridDim.x * blockDim.x must equal width, gridDim.y * blockDim.y must equal height

__device__ int index(long long x, long long y, long long stride) {
    return (x + y * stride);
}

extern "C" __global__ void kernel_entry(int8_t* ptr, int width, int height) {
    const long long x = blockIdx.x * blockDim.x + threadIdx.x;
    const long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    // Example operation: update grid based on some condition
    ptr[index(x, y, static_cast<long long>(width))] = 1; // Set cell to occupied

    // Inject out-of-bounds write vulnerability by shifting the index by +1
    ptr[index(x, y, static_cast<long long>(width)) + 1] = 1; // Out-of-bounds write
}
