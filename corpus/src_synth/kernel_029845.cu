// task: 3D JFA using shared memory for local voxel data (float).
// injection_type: safe

#include <cuda_runtime.h>

// args:   in_data: input voxel data array
// bounds: gridDim.x * blockDim.x must be >= width, gridDim.y * blockDim.y must be >= height, gridDim.z * blockDim.z must be >= depth
// launch: one block per voxel

__device__ float jfa(float x, float y, float z) {
    // Example JFA function
    return x * y * z;
}

extern "C" __global__ void kernel_entry(const float* in_data, float* out_data, int width, int height, int depth) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x +
                    (blockIdx.y * blockDim.y + threadIdx.y) * width +
                    (blockIdx.z * blockDim.z + threadIdx.z) * width * height;

    if (idx < width * height * depth) {
        float x = static_cast<float>(threadIdx.x);
        float y = static_cast<float>(threadIdx.y);
        float z = static_cast<float>(threadIdx.z);

        out_data[idx] = jfa(x, y, z);
    }
}
