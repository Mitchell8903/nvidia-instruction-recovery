// task: Convert RGB to CIELab `float` out-of-place
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   r: input red channel [0-255], g: input green channel [0-255], b: input blue channel [0-255], l_out: output L value, a_out: output a value, b_out: output b value
// bounds: 0 <= r,g,b <= 255
// launch: grid-stride loop; each thread processes one pixel

__device__ float linearize(float c) {
    return c > 0.04045f ? pow((c + 0.055f) / 1.055f, 2.4f) : c / 12.92f;
}

__device__ void rgb_to_lab(float r, float g, float b, float& l_out, float& a_out, float& b_out) {
    float r_linear = linearize(r / 255.0f);
    float g_linear = linearize(g / 255.0f);
    float b_linear = linearize(b / 255.0f);

    float x = r_linear * 0.4124f + g_linear * 0.3576f + b_linear * 0.1805f;
    float y = r_linear * 0.2126f + g_linear * 0.7152f + b_linear * 0.0722f;
    float z = r_linear * 0.0193f + g_linear * 0.1192f + b_linear * 0.9505f;

    const float ref_x = 0.95047f, ref_y = 1.0f, ref_z = 1.08883f;
    x /= ref_x; y /= ref_y; z /= ref_z;

    x = x > 0.008856f ? pow(x, 1.0f / 3.0f) : 7.787f * x + 16.0f / 116.0f;
    y = y > 0.008856f ? pow(y, 1.0f / 3.0f) : 7.787f * y + 16.0f / 116.0f;
    z = z > 0.008856f ? pow(z, 1.0f / 3.0f) : 7.787f * z + 16.0f / 116.0f;

    l_out = 116.0f * y - 16.0f;
    a_out = 500.0f * (x - y);
    b_out = 200.0f * (y - z);
}

extern "C" __global__ void kernel_entry(char* r, char* g, char* b, float* l_out, float* a_out, float* b_out, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    long long idx = (long long)y * width + x;
    rgb_to_lab(r[idx], g[idx], b[idx], l_out[idx], a_out[idx], b_out[idx]);
}
