// task: Compute curl of a 2D scalar field (float to float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   in_data: input scalar field, out_curl: output curl values, width: grid width, height: grid height
// bounds: width > 1, height > 1
// launch: (width/32+1) x (height/32+1)
extern "C" __global__ void kernel_entry(float* in_data, float* out_curl, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x > 0 && x < width - 1 && y > 0 && y < height - 1) {
        float v_x_p = in_data[(y + 1) * width + x];
        float v_y_p = in_data[y * width + (x + 1)];
        float v_x_m = in_data[(y - 1) * width + x];
        float v_y_m = in_data[y * width + (x - 1)];

        out_curl[y * width + x] = (v_x_p - v_x_m) / 2.0f - (v_y_p - v_y_m) / 2.0f;
    }
}
