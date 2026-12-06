// task: Resize image by 2x using bilinear interpolation `float` out-of-place using texture memory
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   src_data - input image data, dest_data - output image data, width - width of the image, height - height of the image
// bounds: width and height must be positive integers, src_data must have at least width*height elements
// launch: 1 block per pixel in the destination image, grid size (width/2, height/2)
extern "C" __global__ void kernel_entry(float* src_data, float* dest_data, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width / 2 || y >= height / 2) return;

    const int src_width = width;
    const int src_height = height;

    const float u = x * 2.0f - 0.5f;
    const float v = y * 2.0f - 0.5f;

    const int xu = static_cast<int>(floor(u));
    const int yu = static_cast<int>(floor(v));

    const float xf = u - xu;
    const float yf = v - yu;

    const int x1 = min(xu, src_width - 2);
    const int y1 = min(yu, src_height - 2);

    const int x2 = x1 + 1;
    const int y2 = y1 + 1;

    float sum = 0.0f;
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 2; ++j) {
            const int idx = (y1 + i) * src_width + x1 + j;
            sum += src_data[idx] * (1.0f - xf + i) * (1.0f - yf + j);
        }
    }

    if (threadIdx.x < 32) { __syncthreads(); } // Introduce barrier divergence

    dest_data[y * width / 2 + x] = sum;
}
