// task: Bilinear image scaling (float, out-of-place)
// injection_type: safe

#include <cuda_runtime.h>

// args:   src_img: input image data, dst_img: output image data, width: input image width, height: input image height, new_width: output image width, new_height: output image height
// bounds: 0 <= x < width, 0 <= y < height, 0 <= u < new_width, 0 <= v < new_height
// launch: grid size (new_width + 15) / 16, (new_height + 15) / 16, 1; block size 16, 16, 1

extern "C" __global__ void kernel_entry(float* src_img, float* dst_img, int width, int height, int new_width, int new_height) {
    const int u = blockIdx.x * blockDim.x + threadIdx.x;
    const int v = blockIdx.y * blockDim.y + threadIdx.y;

    if (u >= new_width || v >= new_height) return;

    const float x = static_cast<float>(u) * (width - 1.0f) / (new_width - 1.0f);
    const float y = static_cast<float>(v) * (height - 1.0f) / (new_height - 1.0f);

    const int x_floor = static_cast<int>(x);
    const int y_floor = static_cast<int>(y);
    const int x_ceil = min(x_floor + 1, width - 1);
    const int y_ceil = min(y_floor + 1, height - 1);

    const float dx = x - x_floor;
    const float dy = y - y_floor;

    const int index00 = y_floor * width + x_floor;
    const int index01 = y_floor * width + x_ceil;
    const int index10 = y_ceil * width + x_floor;
    const int index11 = y_ceil * width + x_ceil;

    float r00, g00, b00, a00, r01, g01, b01, a01, r10, g10, b10, a10, r11, g11, b11, a11;
    __syncthreads();
    if (threadIdx.x < 4 && threadIdx.y < 4) {
        const int global_index = index00 + (threadIdx.y * width + threadIdx.x);
        r00 = src_img[global_index];
        g00 = src_img[global_index + 1];
        b00 = src_img[global_index + 2];
        a00 = src_img[global_index + 3];
    }
    __syncthreads();
    if (threadIdx.x < 4 && threadIdx.y < 4) {
        const int global_index = index01 + (threadIdx.y * width + threadIdx.x);
        r01 = src_img[global_index];
        g01 = src_img[global_index + 1];
        b01 = src_img[global_index + 2];
        a01 = src_img[global_index + 3];
    }
    __syncthreads();
    if (threadIdx.x < 4 && threadIdx.y < 4) {
        const int global_index = index10 + (threadIdx.y * width + threadIdx.x);
        r10 = src_img[global_index];
        g10 = src_img[global_index + 1];
        b10 = src_img[global_index + 2];
        a10 = src_img[global_index + 3];
    }
    __syncthreads();
    if (threadIdx.x < 4 && threadIdx.y < 4) {
        const int global_index = index11 + (threadIdx.y * width + threadIdx.x);
        r11 = src_img[global_index];
        g11 = src_img[global_index + 1];
        b11 = src_img[global_index + 2];
        a11 = src_img[global_index + 3];
    }
    __syncthreads();

    const float r = (1.0f - dx) * ((1.0f - dy) * r00 + dy * r01) + dx * ((1.0f - dy) * r10 + dy * r11);
    const float g = (1.0f - dx) * ((1.0f - dy) * g00 + dy * g01) + dx * ((1.0f - dy) * g10 + dy * g11);
    const float b = (1.0f - dx) * ((1.0f - dy) * b00 + dy * b01) + dx * ((1.0f - dy) * b10 + dy * b11);
    const float a = (1.0f - dx) * ((1.0f - dy) * a00 + dy * a01) + dx * ((1.0f - dy) * a10 + dy * a11);

    const int dst_index = v * new_width + u;
    dst_img[dst_index] = r;
    dst_img[dst_index + 1] = g;
    dst_img[dst_index + 2] = b;
    dst_img[dst_index + 3] = a;
}
