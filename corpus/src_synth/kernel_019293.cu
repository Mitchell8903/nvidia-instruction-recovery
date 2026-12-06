// task: Disparity map refinement using image gradients (float, 3x3 window)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   left_image: input left image
//         right_image: input right image
//         disparity_map: output disparity map
// bounds: left and right images have same dimensions
// launch: grid stride loop, each thread processes a pixel

__device__ float compute_gradient(float *image, int width, int x, int y) {
    float sum = 0.0f;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            sum += image[(y + i) * width + (x + j)] * ((i * i + j * j));
        }
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float *left_image, float *right_image, float *disparity_map, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ float left_grad[3 * 3];
    __shared__ float right_grad[3 * 3];

    // Load gradient data into shared memory
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            left_grad[(i + 1) * 3 + (j + 1)] = compute_gradient(left_image, width, x + i, y + j);
            right_grad[(i + 1) * 3 + (j + 1)] = compute_gradient(right_image, width, x + i, y + j);
        }
    }

    // Introduce barrier divergence
    if (threadIdx.x < blockDim.x / 2) {
        __syncthreads();
    }

    // Compute disparity
    float left_value = left_image[y * width + x];
    float min_error = 1e9;
    int best_disp = 0;

    for (int d = -10; d <= 10; ++d) {
        if (x + d >= 0 && x + d < width) {
            float right_value = right_image[y * width + (x + d)];
            float error = abs(left_value - right_value);
            if (error < min_error) {
                min_error = error;
                best_disp = d;
            }
        }
    }

    // Refine disparity using gradients
    float refined_disp = best_disp + 0.1f * (left_grad[5] - right_grad[5]);

    disparity_map[y * width + x] = refined_disp;
}
