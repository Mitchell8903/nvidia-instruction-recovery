// task: 3D forward Db2 DWT with fused absolute value for Z-slices (float)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float abs_value(float x) {
    return x < 0 ? -x : x;
}

extern "C" __global__ void kernel_entry(
    const float* __restrict__ input,
    float* __restrict__ output,
    int width,
    int height,
    int depth
) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < width * height * depth) {
        const int z = idx / (width * height);
        const int y = (idx % (width * height)) / width;
        const int x = idx % width;

        // Perform 3D forward Db2 DWT with fused absolute value for Z-slices
        // This is a simplified example; actual implementation may vary
        float val = input[idx];
        if (x > 0) {
            val -= input[idx - 1]; // Original line
        }
        if (y > 0) {
            val += input[idx - width]; // Original line
        }
        if (z > 0) {
            val -= input[idx - width * height]; // Original line
        }

        output[idx + 1] = abs_value(val); // Out-of-bounds write
    }
}
