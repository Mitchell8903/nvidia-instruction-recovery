// task: Disparity hole filling by inpainting using local neighborhoods (int16)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   d_disp_in: input disparity map (int16), d_disp_out: output disparity map (int16)
// bounds: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height
// launch: 2D grid of blocks with shared memory for local neighborhoods

extern "C" __global__ void kernel_entry(int16_t* d_disp_in, int16_t* d_disp_out) {
    const int width = blockDim.x * gridDim.x;
    const int height = blockDim.y * gridDim.y;

    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ int16_t shared_disp[3][3];

    // Load neighborhood into shared memory
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            const int sx = x + dx;
            const int sy = y + dy;

            if (sx >= 0 && sx < width && sy >= 0 && sy < height) {
                shared_disp[dy + 1][dx + 1] = d_disp_in[sy * width + sx];
            } else {
                shared_disp[dy + 1][dx + 1] = 0; // Fill with default value for out-of-bounds
            }
        }
    }

    // __syncthreads(); // Removed the sync here

    // Fill hole in the center of the neighborhood
    if (shared_disp[1][1] == 0) {
        int16_t sum = 0;
        int count = 0;

        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                if (shared_disp[dy + 1][dx + 1] != 0) {
                    sum += shared_disp[dy + 1][dx + 1];
                    count++;
                }
            }
        }

        if (count > 0) {
            d_disp_out[y * width + x] = sum / count;
        } else {
            d_disp_out[y * width + x] = 0; // Fill with default value for completely out-of-bounds neighborhood
        }
    } else {
        d_disp_out[y * width + x] = shared_disp[1][1];
    }
}
