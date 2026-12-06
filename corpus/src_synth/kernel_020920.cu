// task: 3D Average Pooling (2x2x2 kernel, stride 2)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: input data, output: output data, width: input width, height: input height, depth: input depth
// bounds: width, height, depth are positive integers
// launch: gridDim.x = (width + 1) / 2, gridDim.y = (height + 1) / 2, gridDim.z = (depth + 1) / 2; blockDim.x = blockDim.y = blockDim.z = 1

extern "C" __global__ void kernel_entry(const float* input, float* output, int width, int height, int depth) {
    const int x = blockIdx.x * 2;
    const int y = blockIdx.y * 2;
    const int z = blockIdx.z * 2;

    if (x + 1 < width && y + 1 < height && z + 1 < depth) {
        float sum = 0.0f;
        for (int dx = 0; dx <= 2; ++dx) { // Modified line
            for (int dy = 0; dy <= 2; ++dy) { // Modified line
                for (int dz = 0; dz <= 2; ++dz) { // Modified line
                    const int idx = z + dz + (y + dy) * depth + (x + dx) * height * depth;
                    sum += input[idx]; // Potential out-of-bounds read
                }
            }
        }
        output[z / 2 + (y / 2) * (depth / 2) + (x / 2) * (height / 2) * (depth / 2)] = sum / 8.0f;
    }
}
