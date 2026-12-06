// task: Batched Nearest Neighbor downsampling for multiple float images
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in_data (input float image), out_data (output float image), width (image width), height (image height), stride_in (input stride), stride_out (output stride)
// bounds: width > 0, height > 0, stride_in >= width * sizeof(float), stride_out >= width * sizeof(float)
// launch: grid size (height / blockDim.y, (width + blockDim.x - 1) / blockDim.x), block size (blockDim.x, blockDim.y)

extern "C" __global__ void kernel_entry(const float* in_data, float* out_data, int width, int height, int stride_in, int stride_out) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    float nearest_value = in_data[y * stride_in + x];
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int nx = x + i;
            int ny = y + j;
            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                float value = in_data[ny * stride_in + nx];
                if (value < nearest_value) {
                    nearest_value = value;
                }
            }
        }
    }

    out_data[y * stride_out + x] = nearest_value; // WAW race here
}
