// task: Convert YUV to RGB `float` out-of-place
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   yuv420p_y_ptr (pointer to Y plane), yuv420p_u_ptr (pointer to U plane), yuv420p_v_ptr (pointer to V plane), output_rgb_ptr (pointer to output RGB buffer)
// bounds: width and height must be even, no negative dimensions
// launch: grid-stride loop with width/2 x height blocks

__device__ float clip_to_0_1(float value) {
    return max(0.0f, min(1.0f, value));
}

extern "C" __global__ void kernel_entry(const char* yuv420p_y_ptr, const char* yuv420p_u_ptr, const char* yuv420p_v_ptr, float* output_rgb_ptr, int width, int height) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(width * height)) return;

    const int y = idx / width;
    const int x = idx % width;

    const char Y = yuv420p_y_ptr[y * width + x];
    const char U = yuv420p_u_ptr[(y >> 1) * (width >> 1) + (x >> 1)];
    const char V = yuv420p_v_ptr[(y >> 1) * (width >> 1) + (x >> 1)];

    const float Y_f = static_cast<float>(Y);
    const float U_f = static_cast<float>(U - 128.0f);
    const float V_f = static_cast<float>(V - 128.0f);

    float R = clip_to_0_1(1.164f * (Y_f + 1.596f * V_f));
    float G = clip_to_0_1(1.164f * (Y_f - 0.392f * U_f - 0.813f * V_f));
    float B = clip_to_0_1(1.164f * (Y_f + 2.018f * U_f));

    output_rgb_ptr[idx] = R;
    // Removed __syncthreads()
    output_rgb_ptr[idx + width * height] = G;
    output_rgb_ptr[idx + 2 * width * height] = B;
}
