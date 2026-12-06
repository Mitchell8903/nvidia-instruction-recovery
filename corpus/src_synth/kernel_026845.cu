// task: Resize 512x512 uint8_t image to 8x8 float using texture fetches and nearest neighbor, then compute median pixel value
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ __forceinline__ float get_median(float a, float b, float c, float d) {
    float arr[4] = {a, b, c, d};
    for (int i = 1; i < 4; ++i) {
        if (arr[i] < arr[i - 1]) {
            float temp = arr[i];
            arr[i] = arr[i - 1];
            arr[i - 1] = temp;
        }
    }
    return arr[1];
}

extern "C" __global__ void kernel_entry(const unsigned char* input, float* output) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 8 && y < 8) {
        float median_value = 0.0f;
        for (int i = 0; i < 64; ++i) {
            const int src_x = __umul24(i % 8, 6);
            const int src_y = __umul24(i / 8, 6);
            const unsigned char pixel = input[(src_y * 512 + src_x)];
            median_value += static_cast<float>(pixel) / 255.0f;
        }
        output[y * 8 + x] = get_median(median_value, 0.0f, 0.0f, 0.0f);
    }
}
