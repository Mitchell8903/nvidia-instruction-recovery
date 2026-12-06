// task: JFA propagation, using `__ldg` for input data (float).
// injection_type: safe

#include <cuda_runtime.h>

// args:   in_data: input float data with __ldg load
// bounds: 0 <= x < width, 0 <= y < height, 0 <= z < depth
// launch: grid-stride loop over (x, y, z)
extern "C" __global__ void kernel_entry(const float* in_data, float* out_data, int width, int height, int depth) {
    const long long x = blockIdx.x * blockDim.x + threadIdx.x;
    const long long y = blockIdx.y * blockDim.y + threadIdx.y;
    const long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x < width && y < height && z < depth) {
        // Example operation: simple copy with __ldg
        out_data[z * height * width + y * width + x] = __ldg(&in_data[z * height * width + y * width + x]);
    }
}
