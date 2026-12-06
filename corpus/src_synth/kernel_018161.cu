// task: Compute Sobel Y gradient (int32, global memory, for larger dynamic range)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   in: input image data, out: output gradient data
// bounds: in is a 2D array of int32 values, out is the same size as in
// launch: grid stride loop, each thread computes one pixel's gradient
extern "C" __global__ void kernel_entry(int32_t* in, int32_t* out, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 1 || x >= width - 1 || y < 1 || y >= height - 1) {
        return; // Boundary conditions
    }

    long long sum = 0;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int idx = (y + i) * width + (x + j);
            int pixel_value = in[idx];
            sum += pixel_value * ((i == 0) ? 0 : (i < 0 ? -1 : 1)) * ((j == 0) ? 2 : (j < 0 ? -1 : 1));
        }
    }

    out[y * width + x] = static_cast<int32_t>(sum);
}
