// task: CEM generate isosurface data from 3D field (float)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* field, float isovalue, float* output, int width, int height, int depth) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= width || y >= height || z >= depth) return;

    long long index = static_cast<long long>(z) * width * height + y * width + x;
    float value = field[index];

    // Injection: Shift write index by +1
    output[index + 1] = value;  // Out-of-bounds write

    if (value > isovalue) {
        output[index] = 1.0f;
    } else if (value < isovalue) {
        output[index] = -1.0f;
    } else {
        output[index] = 0.0f;
    }
}
