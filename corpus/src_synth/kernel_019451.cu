// task: Convert disparity map to confidence map based on texture entropy (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   disparity_map_in: input disparity map (float), width: int, height: int, output_confidence_map_out: output confidence map (float)
// bounds: width and height are positive integers
// launch: grid-stride loop over the pixels, block size can be any positive integer

__device__ float compute_texture_entropy(float* texture) {
    // Simple approximation of texture entropy using variance
    float sum = 0.0f;
    for (int i = 0; i < 9; ++i) {
        sum += texture[i] * texture[i];
    }
    return __logf(sum);
}

extern "C" __global__ void kernel_entry(float* disparity_map_in, int width, int height, float* output_confidence_map_out) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(width) * height) return;

    // Convert linear index to 2D coordinates
    int x = idx % width;
    int y = idx / width;

    // Compute texture around the pixel (3x3 kernel)
    float texture[9];
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int nx = x + i;
            int ny = y + j;
            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                texture[(i + 1) * 3 + j + 1] = disparity_map_in[ny * width + nx];
            } else {
                texture[(i + 1) * 3 + j + 1] = 0.0f; // Boundary condition
            }
        }
    }

    // Compute texture entropy and store in output confidence map
    float entropy = compute_texture_entropy(texture);
    output_confidence_map_out[idx] = __expf(-entropy); // Confidence is the inverse of entropy
}
