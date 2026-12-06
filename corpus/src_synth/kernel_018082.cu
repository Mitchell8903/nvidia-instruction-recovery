// task: Non-maximum suppression for edge thinning (float32, along gradient direction)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in_image: input image data, out_image: output image data, width: image width, height: image height, gradient_direction: gradient direction data
// bounds: 0 <= x < width, 0 <= y < height, -1.5708 <= gradient_direction < 1.5708 (in radians)
// launch: grid stride loop for efficiency

__device__ float clamp(float value, float min_value, float max_value) {
    return fmaxf(fminf(value, max_value), min_value);
}

extern "C" __global__ void kernel_entry(float* in_image, float* out_image, int width, int height, float* gradient_direction) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int idx = y * width + x;
    const float current_value = in_image[idx];

    __shared__ float shared_data[16][16];
    shared_data[threadIdx.y][threadIdx.x] = current_value;
    __syncthreads();

    bool is_maxima = true;
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            if (dx == 0 && dy == 0) continue;

            int nx = x + dx;
            int ny = y + dy;

            if (nx < 0 || nx >= width || ny < 0 || ny >= height) continue;

            const float neighbor_value = in_image[ny * width + nx];
            const float neighbor_direction = gradient_direction[ny * width + nx];

            // Injected WAW data race: replace atomicAdd with a plain write
            if (dx == 0) {
                if ((neighbor_direction > -1.5708f && neighbor_direction < -0.7854f) ||
                    (neighbor_direction > 0.7854f && neighbor_direction < 1.5708f)) {
                    shared_data[threadIdx.y][threadIdx.x] = neighbor_value; // Plain write instead of atomicAdd
                }
            } else if (dy == 0) {
                if ((neighbor_direction > -0.7854f && neighbor_direction < 0.7854f)) {
                    shared_data[threadIdx.y][threadIdx.x] = neighbor_value; // Plain write instead of atomicAdd
                }
            } else if (dx == dy || dx == -dy) {
                if ((neighbor_direction > 0.2618f && neighbor_direction < 1.309f) ||
                    (neighbor_direction > -1.309f && neighbor_direction < -0.2618f)) {
                    shared_data[threadIdx.y][threadIdx.x] = neighbor_value; // Plain write instead of atomicAdd
                }
            }
        }

        if (!is_maxima) break;
    }

    __syncthreads();

    if (x < width && y < height) {
        out_image[idx] = is_maxima ? current_value : 0.0f;
    }
}
