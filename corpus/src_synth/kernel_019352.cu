// task: Image white balance adjustment (float RGB, gray world assumption)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   in: input image data, out: output image data, width: image width, height: image height
// bounds: 0 <= x < width, 0 <= y < height
// launch: (width + blockDim.x - 1) / blockDim.x threads per block, any number of blocks

extern "C" __global__ void kernel_entry(float* in, float* out, int width, int height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < width * height) {
        int x = idx % width;
        int y = idx / width;

        // Gray world assumption
        float R_sum = 0.0f, G_sum = 0.0f, B_sum = 0.0f;
        for (int iy = max(0, y - 1); iy <= min(height - 1, y + 1); ++iy) {
            for (int ix = max(0, x - 1); ix <= min(width - 1, x + 1); ++ix) {
                int in_idx = iy * width + ix;
                R_sum += in[in_idx * 3];
                G_sum += in[in_idx * 3 + 1];
                B_sum += in[in_idx * 3 + 2];
            }
        }

        // Remove __syncthreads() here to introduce WAR data race
        // __syncthreads();

        float gray_world = (R_sum + G_sum + B_sum) / 9.0f;

        // White balance adjustment
        float R = in[idx * 3] / gray_world;
        float G = in[idx * 3 + 1] / gray_world;
        float B = in[idx * 3 + 2] / gray_world;

        out[idx * 3] = R;
        out[idx * 3 + 1] = G;
        out[idx * 3 + 2] = B;
    }
}
