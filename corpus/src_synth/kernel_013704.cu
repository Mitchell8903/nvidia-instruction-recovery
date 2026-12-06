// task: TV regularization, float, in-place, using `__shfl_sync` for neighborhood data
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: input image data, output: output image data, width: width of the image, height: height of the image, lambda: regularization parameter
// bounds: width > 0, height > 0
// launch: grid stride loop over (width, height)
extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height, float lambda) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 0 || x >= width || y < 0 || y >= height) return;

    long long idx = static_cast<long long>(y) * width + x;

    float current_value = input[idx];
    float laplacian = 0.0f;

    // Calculate Laplacian using neighborhood data
    if (x > 0) laplacian += input[idx - 1];
    if (x < width - 1) laplacian += input[idx + 1];
    if (y > 0) laplacian += input[idx - width];
    if (y < height - 1) laplacian += input[idx + width];

    // Apply TV regularization
    output[idx] = current_value - lambda * laplacian; // Removed __syncthreads() here
}
