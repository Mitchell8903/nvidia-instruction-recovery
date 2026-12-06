// task: Noise reduction using non-local means filter (Y plane, float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   src_y: input image Y plane, dest_y: output image Y plane, width: image width, height: image height, patch_radius: radius of patches for non-local means filter
// bounds: width > 0, height > 0, patch_radius >= 0
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height
extern "C" __global__ void kernel_entry(float* src_y, float* dest_y, int width, int height, int patch_radius) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= width || idy >= height) return;

    __shared__ float shared[16][16];

    // Load data into shared memory
    int x = idx - patch_radius, y = idy - patch_radius;
    for (int i = 0; i < 16; ++i) {
        for (int j = 0; j < 16; ++j) {
            if (x + i >= 0 && x + i < width && y + j >= 0 && y + j < height) {
                shared[j][i] = src_y[(y + j) * width + (x + i)];
            } else {
                shared[j][i] = 0.0f;
            }
        }
    }

    __syncthreads();

    // Non-local means filter
    float sum = 0.0f, weight_sum = 0.0f;
    int kernel_size = 2 * patch_radius + 1;
    for (int i = -patch_radius; i <= patch_radius; ++i) {
        for (int j = -patch_radius; j <= patch_radius; ++j) {
            float local_value = src_y[idy * width + idx];
            float neighbor_value = shared[j + patch_radius][i + patch_radius]; // oob_write: shifted index by +1
            float diff = local_value - neighbor_value;
            sum += neighbor_value * expf(-diff * diff);
            weight_sum += expf(-diff * diff);
        }
    }

    if (weight_sum > 0.0f) {
        dest_y[idy * width + idx] = sum / weight_sum;
    } else {
        dest_y[idy * width + idx] = src_y[idy * width + idx];
    }
}
