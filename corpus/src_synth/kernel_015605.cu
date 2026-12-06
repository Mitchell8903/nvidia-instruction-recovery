// task: Apply `float` sponge layer boundary conditions to damp waves in 3D.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   data - 3D array of float values
// bounds: data is at least (1, 1, 1) and has padding on all sides to handle boundary conditions
// launch: grid stride loop with block size (8, 8, 8)
extern "C" __global__ void kernel_entry(float* data, int width, int height, int depth) {
    const long long x = blockIdx.x * blockDim.x + threadIdx.x;
    const long long y = blockIdx.y * blockDim.y + threadIdx.y;
    const long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x > 0 && x < width - 1 && y > 0 && y < height - 1 && z > 0 && z < depth - 1) {
        return; // Skip inner cells
    }

    const long long idx = z * width * height + y * width + x;
    data[idx + 1] *= 0.9f; // Out-of-bounds write: shift index by +1
}
