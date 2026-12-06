// task: Compute Screen Space Ambient Occlusion (SSAO) (float, hemisphere sampling, depth buffer)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   screen_width: int, screen_height: int, depth_buffer: float*, occlusion_buffer: float*
// bounds: screen_width > 0, screen_height > 0, depth_buffer is valid for [0, width*height-1], occlusion_buffer is valid for [0, width*height-1]
// launch: grid-stride loop with one thread per pixel

extern "C" __global__ void kernel_entry(int screen_width, int screen_height, float* depth_buffer, float* occlusion_buffer) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= screen_width || y >= screen_height) return;

    const int index = y * screen_width + x;
    const float depth = depth_buffer[index];

    float occlusion = 0.0f;
    for (int i = 0; i < 4; ++i) {
        // Hemisphere sampling
        const float u = ((float)i / 4.0f) * M_PI * 2.0f;
        const float v = acos((float)(2 * i + 1) / 6.0f - 0.5f);
        const float x_sample = cos(u) * sin(v);
        const float y_sample = sin(u) * sin(v);
        const float z_sample = cos(v);

        const int depth_x = x + (int)(x_sample * screen_width * 0.25f);
        const int depth_y = y + (int)(y_sample * screen_height * 0.25f);

        if (depth_x >= 0 && depth_x < screen_width && depth_y >= 0 && depth_y < screen_height) {
            const int depth_index = depth_y * screen_width + depth_x;
            const float neighbor_depth = depth_buffer[depth_index];
            occlusion += depth > neighbor_depth ? 1.0f : 0.0f;
        }
    }

    occlusion /= 4.0f;
    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }
    occlusion_buffer[index] = occlusion;
}
