// task: Update a 3D scalar field with a source term from constant memory (float)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* field, const float* source,
    int width, int height, int depth) {
    const long long idx = (blockIdx.x * blockDim.x + threadIdx.x) +
                         (blockIdx.y * blockDim.y + threadIdx.y) * width +
                         (blockIdx.z * blockDim.z + threadIdx.z) * width * height;
    if (idx <= width * height * depth) {  // Intentional out-of-bounds write
        field[idx] += source[0];
    }
}
