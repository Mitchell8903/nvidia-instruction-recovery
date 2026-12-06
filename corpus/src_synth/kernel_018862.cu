// task: Isolate large connected regions from a binary mask (area filtering, after CCL)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input_mask: pointer to binary mask, output_mask: pointer to output mask, min_size: minimum region size
// bounds: input_mask is a 2D array with width and height; output_mask has the same dimensions as input_mask
// launch: grid.x = (width + blockDim.x - 1) / blockDim.x; grid.y = (height + blockDim.y - 1) / blockDim.y; block.x, block.y

__device__ bool is_valid(long long x, long long y, int width, int height) {
    return x >= 0 && x < width && y >= 0 && y < height;
}

extern "C" __global__ void kernel_entry(char* input_mask, char* output_mask, int min_size, int width, int height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (!is_valid(x, y, width, height)) return;

    // Shared memory for the region IDs
    __shared__ char region_ids[16][16];

    // Load the value from global memory into shared memory
    region_ids[threadIdx.y][threadIdx.x] = input_mask[y * width + x];
    __syncthreads();

    if (region_ids[threadIdx.y][threadIdx.x] != 0) {
        int current_id = region_ids[threadIdx.y][threadIdx.x];

        // Check the neighboring pixels
        bool is_largest = true;
        for (int dx = -1; dx <= 1; ++dx) {
            for (int dy = -1; dy <= 1; ++dy) {
                if (dx == 0 && dy == 0) continue;

                long long nx = x + dx, ny = y + dy;
                if (!is_valid(nx, ny, width, height)) continue;

                char neighbor_id = region_ids[ny / blockDim.y % 16][nx / blockDim.x % 16];
                if (neighbor_id != 0 && neighbor_id != current_id) {
                    is_largest = false;
                    break;
                }
            }
        }

        // Write the output to global memory
        if (is_largest) {
            int size = 0;
            for (int dx = -1; dx <= 1; ++dx) {
                for (int dy = -1; dy <= 1; ++dy) {
                    long long nx = x + dx, ny = y + dy;
                    if (!is_valid(nx, ny, width, height)) continue;

                    char neighbor_id = region_ids[ny / blockDim.y % 16][nx / blockDim.x % 16];
                    if (neighbor_id == current_id) {
                        ++size;
                    }
                }
            }

            if (size >= min_size) {
                output_mask[y * width + x] = current_id; // OOB WRITE: out of bounds write here
            } else {
                output_mask[y * width + x] = 0;
            }
        }
    } else {
        output_mask[y * width + x] = 0;
    }
}
