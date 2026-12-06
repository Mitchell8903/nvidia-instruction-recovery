// task: Laplacian 3x3 filter `float` out-of-place
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   src (input image), dst (output image), width, height
// bounds: src is at least width*height floats, dst has enough space for width*height floats
// launch: 1D block and grid size that covers the entire image

extern "C" __global__ void kernel_entry(float *src, float *dst, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= 0 && x < width && y >= 0 && y < height) {
        float laplacian = -4.0f * src[y * width + x];
        int offsets[8] = {-width-1, -width, -width+1, -1, 1, width-1, width, width+1};
        for (int i = 0; i < 8; ++i) {
            int nx = x + offsets[i] % width;
            int ny = y + offsets[i] / width;
            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                laplacian += src[ny * width + nx];
            }
        }
        dst[y * width + x] = laplacian; // Removed __syncthreads()
    }
}
