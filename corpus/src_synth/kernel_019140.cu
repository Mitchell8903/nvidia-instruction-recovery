// task: Warped image gradient computation (gradient of I2(x+u, y+v), float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   I1: input image 1, I2: input image 2, u: displacement in x, v: displacement in y, grad_u: output gradient in u, grad_v: output gradient in v
// bounds: I1 and I2 are of size width * height, -width/2 <= u < width/2, -height/2 <= v < height/2
// launch: 1D grid with blockDim.x threads

extern "C" __global__ void kernel_entry(float* I1, float* I2, float* grad_u, float* grad_v, int width, int height, float u, float v) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(width * height)) {
        int x = idx % width;
        int y = idx / width;

        float I1_xy = I1[y * width + x];
        float I2_xu_yv = I2[(y + static_cast<int>(roundf(v))) * width + (x + static_cast<int>(roundf(u)))];

        if (idx < static_cast<long long>((height - 1) * width)) {
            int y_n = y + 1;
            float I1_yn_x = I1[y_n * width + x];
            float I2_xu_ynv = I2[(y_n + static_cast<int>(roundf(v))) * width + (x + static_cast<int>(roundf(u)))];

            grad_u[idx] = I2_xu_ynv - I2_xu_yv;  // WAW race here
        } else {
            grad_u[idx] = 0.0f;
        }

        if (idx % width != 0) {
            int x_w = x + 1;
            float I1_y_xw = I1[y * width + x_w];
            float I2_xwu_yv = I2[(y + static_cast<int>(roundf(v))) * width + x_w];

            grad_v[idx] = (I2_xwu_yv - I2_xu_yv) / 1.0f;
        } else {
            grad_v[idx] = 0.0f;
        }
    }
}
