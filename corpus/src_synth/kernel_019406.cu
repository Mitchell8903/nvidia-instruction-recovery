// task: Normalized SAD (NSAD) cost (uint8, 5x5 window, global memory)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   left: pointer to input image in global memory, width: width of the input image in pixels, height: height of the input image in pixels, x: starting x position of the window, y: starting y position of the window
// bounds: 0 <= x < width - 4 and 0 <= y < height - 4
// launch: grid-stride loop with block size (16, 16) and dynamic shared memory allocation

extern "C" __global__ void kernel_entry(const unsigned char* left, int width, int height, int x, int y)
{
    const int window_size = 5;
    const int half_window = window_size / 2;

    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= (width - 4) * (height - 4))
        return;

    int global_x = x + index % (width - 4);
    int global_y = y + index / (width - 4);

    unsigned char ref_pixel = left[(global_y * width + global_x) * window_size * window_size];

    __shared__ unsigned char shared[window_size * window_size];
    int shared_idx = threadIdx.y * window_size + threadIdx.x;
    shared[shared_idx] = left[(global_y * width + global_x + half_window - threadIdx.x) * window_size * window_size + (half_window - threadIdx.y)];
    // Removed __syncthreads();

    unsigned long long sad = 0;
    for (int i = 0; i < window_size; ++i)
    {
        for (int j = 0; j < window_size; ++j)
        {
            int row_offset = half_window - i;
            int col_offset = half_window - j;
            unsigned char pixel = shared[i * window_size + j];
            sad += abs((int)pixel - (int)ref_pixel);
        }
    }

    // Store the result in global memory or perform further operations here
}
