// task: Bernsen's adaptive thresholding using texture memory for neighborhood access
// injection_type: raw_data_race

#include <cuda_runtime.h>

#define THREADS_PER_BLOCK 16

extern "C" __global__ void kernel_entry(char *output, char *input, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    extern __shared__ char shared_input[];

    // Load data into shared memory
    const int idx = y * width + x;
    shared_input[threadIdx.y * blockDim.x + threadIdx.x] = input[idx];

    // Remove the syncthreads() here to introduce a read-after-write race
    // __syncthreads();

    // Get neighborhood values from shared memory
    char top_left = (x > 0 && y > 0) ? shared_input[(threadIdx.y - 1) * blockDim.x + (threadIdx.x - 1)] : 255;
    char top = (y > 0) ? shared_input[(threadIdx.y - 1) * blockDim.x + threadIdx.x] : 255;
    char top_right = (x < width - 1 && y > 0) ? shared_input[(threadIdx.y - 1) * blockDim.x + (threadIdx.x + 1)] : 255;
    char left = (x > 0) ? shared_input[threadIdx.y * blockDim.x + (threadIdx.x - 1)] : 255;
    char center = shared_input[threadIdx.y * blockDim.x + threadIdx.x];
    char right = (x < width - 1) ? shared_input[threadIdx.y * blockDim.x + (threadIdx.x + 1)] : 255;
    char bottom_left = (x > 0 && y < height - 1) ? shared_input[(threadIdx.y + 1) * blockDim.x + (threadIdx.x - 1)] : 255;
    char bottom = (y < height - 1) ? shared_input[(threadIdx.y + 1) * blockDim.x + threadIdx.x] : 255;
    char bottom_right = (x < width - 1 && y < height - 1) ? shared_input[(threadIdx.y + 1) * blockDim.x + (threadIdx.x + 1)] : 255;

    // Calculate threshold
    char min_val = center;
    char max_val = center;

    if (top_left != 255) {
        min_val = min(min_val, top_left);
        max_val = max(max_val, top_left);
    }
    if (top != 255) {
        min_val = min(min_val, top);
        max_val = max(max_val, top);
    }
    if (top_right != 255) {
        min_val = min(min_val, top_right);
        max_val = max(max_val, top_right);
    }
    if (left != 255) {
        min_val = min(min_val, left);
        max_val = max(max_val, left);
    }
    if (right != 255) {
        min_val = min(min_val, right);
        max_val = max(max_val, right);
    }
    if (bottom_left != 255) {
        min_val = min(min_val, bottom_left);
        max_val = max(max_val, bottom_left);
    }
    if (bottom != 255) {
        min_val = min(min_val, bottom);
        max_val = max(max_val, bottom);
    }
    if (bottom_right != 255) {
        min_val = min(min_val, bottom_right);
        max_val = max(max_val, bottom_right);
    }

    char threshold = (max_val + min_val) / 2;

    // Apply Bernsen's thresholding
    output[idx] = (center < threshold) ? 0 : 255;
}
