// task: Perform a watershed algorithm for peak segmentation in 2D MS images (float, shared memory)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   d_image: input image data, d_labels: output labels, width: image width, height: image height
// bounds: width > 0, height > 0
// launch: (width+31)/32 * (height+31)/32, <<<>>> block size: 32x32

extern "C" __global__ void kernel_entry(float* d_image, int* d_labels, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ float s_min_neighbors[32][32];
    __shared__ int s_labels[32][32];

    float min_val = d_image[y * width + x];
    int label = 0;

    // Load neighbors into shared memory
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            const int nx = x + i;
            const int ny = y + j;
            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                s_min_neighbors[threadIdx.y][threadIdx.x] = d_image[ny * width + nx];
                s_labels[threadIdx.y][threadIdx.x] = d_labels[ny * width + nx];
            } else {
                s_min_neighbors[threadIdx.y][threadIdx.x] = __int_as_float(0x7FFFFFFF);
                s_labels[threadIdx.y][threadIdx.x] = -1;
            }
        }
    }

    // Find minimum neighbor
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            if (s_min_neighbors[i][j] < min_val) {
                min_val = s_min_neighbors[i][j];
                label = s_labels[i][j];
            }
        }
    }

    // Remove or relocate the __syncthreads() here
    // __syncthreads();

    // Assign label
    if (x == 0 || y == 0 || x == width - 1 || y == height - 1) {
        d_labels[y * width + x] = -1; // Boundary pixels
    } else {
        d_labels[y * width + x] = label;
    }
}
