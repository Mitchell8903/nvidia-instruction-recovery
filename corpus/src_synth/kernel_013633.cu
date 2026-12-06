// task: Total Variation regularization, float, isotropic variant, 3D
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input_data: 3D array of input data, size is (width * height * depth)
// bounds: width > 0, height > 0, depth > 0
// launch: gridDim.x = width / blockDim.x + 1, gridDim.y = height / blockDim.y + 1, gridDim.z = depth / blockDim.z + 1
extern "C" __global__ void kernel_entry(float* input_data, float* output_data, int width, int height, int depth) {
    const long long linear_idx = blockIdx.x * blockDim.x + threadIdx.x +
                                blockIdx.y * blockDim.y * width + threadIdx.y * width +
                                blockIdx.z * blockDim.z * width * height;
    if (linear_idx >= width * height * depth) return;

    const float dx = ((long long)(threadIdx.x + 1) < width ? input_data[linear_idx + 1] : input_data[linear_idx]) - 
                    ((long long)(threadIdx.x) > 0 ? input_data[linear_idx - 1] : input_data[linear_idx]);
    const float dy = ((long long)(threadIdx.y + 1) < height ? input_data[linear_idx + width] : input_data[linear_idx]) - 
                    ((long long)(threadIdx.y) > 0 ? input_data[linear_idx - width] : input_data[linear_idx]);
    const float dz = ((long long)(threadIdx.z + 1) < depth ? input_data[linear_idx + width * height] : input_data[linear_idx]) - 
                    ((long long)(threadIdx.z) > 0 ? input_data[linear_idx - width * height] : input_data[linear_idx]);

    if (threadIdx.x < width / 2) {
        __syncthreads();
    }

    output_data[linear_idx] = sqrtf(dx * dx + dy * dy + dz * dz);
}
