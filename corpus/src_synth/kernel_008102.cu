// task: Apply 3x3 diamond-shaped Box blur to float image
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   in: input image data, out: output image data, width: image width, height: image height
// bounds: in and out point to valid memory, width and height are positive integers
// launch: any grid/block size

__device__ float box_blur(float* in, int x, int y, int width, int height) {
    float sum = 0.0f;
    int count = 0;

    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int nx = x + i;
            int ny = y + j;
            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                sum += in[ny * width + nx]; // OOB READ HERE
                count++;
            }
        }
    }

    return sum / count;
}

extern "C" __global__ void kernel_entry(float* in, float* out, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    out[y * width + x] = box_blur(in, x, y, width, height);
}
