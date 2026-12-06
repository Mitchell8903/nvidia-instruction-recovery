// task: Post-process reconstructed image, float, median filter, 3D, shared memory
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   in_image - input 3D image data (float)
//         out_image - output 3D image data (float)
// bounds: grid.x * blockDim.x <= width, grid.y * blockDim.y <= height, grid.z * blockDim.z <= depth
// launch: one block per pixel, full shared memory usage

extern "C" __global__ void kernel_entry(float* in_image, float* out_image, int width, int height, int depth) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= width || y >= height || z >= depth) return;

    extern __shared__ float shared[];
    const int shared_width = blockDim.x + 2;
    const int shared_height = blockDim.y + 2;
    const int shared_depth = blockDim.z + 2;

    const int idx = z * depth * width + y * width + x;

    // Load border values into shared memory
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            for (int k = -1; k <= 1; ++k) {
                int sx = x + i;
                int sy = y + j;
                int sz = z + k;
                if (sx < 0) sx = 0; else if (sx >= width) sx = width - 1;
                if (sy < 0) sy = 0; else if (sy >= height) sy = height - 1;
                if (sz < 0) sz = 0; else if (sz >= depth) sz = depth - 1;
                int sidx = (k + 1) * shared_width * shared_height + (j + 1) * shared_width + i + 1;
                shared[sidx] = in_image[sz * height * width + sy * width + sx];
            }
        }
    }

    __syncthreads();

    // Compute median
    float values[27];
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            for (int k = -1; k <= 1; ++k) {
                int sidx = (k + 1) * shared_width * shared_height + (j + 1) * shared_width + i + 1;
                values[(i + 1) * 9 + (j + 1) * 3 + k + 1] = shared[sidx];
            }
        }
    }

    // Sort and find median
    for (int i = 0; i < 27; ++i) {
        for (int j = i + 1; j < 27; ++j) {
            if (values[i] > values[j]) {
                float temp = values[i];
                values[i] = values[j];
                values[j] = temp;
            }
        }
    }

    out_image[idx] = values[13]; // Middle value in sorted list
}
