// task: RGB Bilateral filter 3x3 (half, shared memory)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const uchar4* input, 
    uchar4* output, 
    int width, 
    int height)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 0 || x >= width || y < 0 || y >= height) {
        return;
    }

    __shared__ uchar4 shared_mem[3][3];

    // Load neighbors into shared memory with bounds check
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int sx = x + i;
            int sy = y + j;

            if (sx >= 0 && sx < width && sy >= 0 && sy < height) {
                shared_mem[i+1][j+1] = input[sy * width + sx];
            } else {
                shared_mem[i+1][j+1] = make_uchar4(0, 0, 0, 0);
            }
        }
    }

    // Remove the syncthreads to introduce WAR race
    // __syncthreads();

    // Compute the result for this pixel
    uchar4 center = input[y * width + x];
    int sum_r = 0, sum_g = 0, sum_b = 0, count = 0;

    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            uchar4 pixel = shared_mem[i+1][j+1];
            int diff_r = abs(center.x - pixel.x);
            int diff_g = abs(center.y - pixel.y);
            int diff_b = abs(center.z - pixel.z);

            if (diff_r < 2 && diff_g < 2 && diff_b < 2) {
                sum_r += pixel.x;
                sum_g += pixel.y;
                sum_b += pixel.z;
                ++count;
            }
        }
    }

    output[y * width + x] = make_uchar4(sum_r / count, sum_g / count, sum_b / count, center.w);
}
