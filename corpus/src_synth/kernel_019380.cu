// task: Calculate Hessian matrix for feature blob detection (float, 3x3 window)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   img_data: pointer to input image data (float)
//         width:    width of the input image (int)
//         height:   height of the input image (int)
//         output:   pointer to output Hessian matrix (float*), should be pre-allocated
// bounds: width and height must be at least 3
// launch: grid size (1, 1), block size (width, height)
extern "C" __global__ void kernel_entry(const float* img_data, int width, int height, float* output) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 2 || x >= width - 1 || y < 2 || y >= height - 1) return;

    int idx = y * width + x;

    float c00 = img_data[idx - width - 1];
    float c01 = img_data[idx - width];
    float c02 = img_data[idx - width + 1];
    float c10 = img_data[idx - 1];
    float c11 = img_data[idx];
    float c12 = img_data[idx + 1];
    float c20 = img_data[idx + width - 1];
    float c21 = img_data[idx + width];
    float c22 = img_data[idx + width + 1];

    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }

    float hxx = (c22 - 2 * c12 + c02) - (c20 - 2 * c10 + c00);
    float hxy = (c22 - c12) - (c20 - c10);
    float hyy = (c22 - 2 * c12 + c02) - (c21 - 2 * c11 + c01);

    output[idx] = hxx;
    output[width * height + idx] = hxy;
    output[2 * width * height + idx] = hyy;
}
