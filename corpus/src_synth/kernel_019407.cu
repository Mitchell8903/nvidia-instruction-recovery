// task: Normalized SSD (NSSD) cost (uint8, 5x5 window, global memory)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   src_data: input data of size [height*width]
// bounds: height and width are multiples of 5
// launch: gridDim.x = (width + 24) / 25, blockDim.x = 25
extern "C" __global__ void kernel_entry(
    const unsigned char *src_data,
    float *dst_costs,
    int height,
    int width
) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= width) return;

    const int y_start = 2;
    const int y_end = height - 3;
    for (int y = y_start; y < y_end; ++y) {
        float sum_squared_diff = 0.0f;
        for (int ky = 0; ky < 5; ++ky) {
            for (int kx = 0; kx < 5; ++kx) {
                const int src_index = (y + ky) * width + (x + kx);
                const unsigned char src_value = src_data[src_index]; // OOB READ
                sum_squared_diff += static_cast<float>(src_value) * src_value;
            }
        }
        const float nssd = sqrtf(sum_squared_diff / 25.0f);
        dst_costs[y * width + x] = nssd;
    }
}
