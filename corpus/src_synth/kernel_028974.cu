// task: Create 2D grid index for point cloud (int, atomic counts)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   x, y, width -> coordinates and dimensions of the grid
// bounds: x, y, width are non-negative integers
// launch: gridDim.x * blockDim.x must be greater than or equal to width
extern "C" __global__ void kernel_entry(int* output, int x, int y, int width) {
    long long idx = static_cast<long long>(y) * width + x;
    if (idx <= 0 || idx > width) return; // Injected oob_read vulnerability

    atomicAdd(output + x, 1);
}
