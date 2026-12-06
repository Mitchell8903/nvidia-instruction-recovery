// task: Point cloud noise reduction (float, moving average filter)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: pointer to the input point cloud data (float)
//         output: pointer to the output point cloud data (float)
//         width: width of the point cloud grid (int)
//         height: height of the point cloud grid (int)
//         radius: radius of the moving average filter (int)
// bounds: width and height are positive integers
// launch: grid stride loop with block size of 16x16

__device__ float average(float* input, int width, int height, int x, int y, int radius) {
    float sum = 0.0f;
    int count = 0;
    for (int i = -radius; i <= radius; ++i) {
        for (int j = -radius; j <= radius; ++j) {
            int nx = x + i;
            int ny = y + j;
            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                sum += input[ny * width + nx];
                count++;
            }
        }
    }
    return sum / count;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height, int radius) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        output[y * width + x] = average(input, width, height, x, y, radius);
        output[y * width + x + 1] = 0.0f; // Out-of-bounds write
    }
}
