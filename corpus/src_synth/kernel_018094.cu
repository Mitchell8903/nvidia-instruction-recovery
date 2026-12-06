// task: Compute HOG gradient magnitude and orientation (float32, per pixel)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   in: input image data, width: image width, height: image height, out_mag: output magnitude, out_dir: output direction
// bounds: width > 0, height > 0
// launch: (1, height), blockDim.x = width

extern "C" __global__ void kernel_entry(const float* in, int width, int height, float* out_mag, float* out_dir) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= width || x == 0 || x == width - 1) return;

    float gx[2], gy[2];
    for (int y = 0; y < height; ++y) {
        gx[0] = in[(y * width + x - 1)];
        gx[1] = in[(y * width + x + 1)];
        gy[0] = in[((y - 1) * width + x)];
        gy[1] = in[((y + 1) * width + x)];

        float dx = (gx[1] - gx[0]) / 2.0f;
        float dy = (gy[1] - gy[0]) / 2.0f;

        out_mag[y * width + x] = sqrtf(dx * dx + dy * dy); // Removed __syncthreads()
        out_dir[y * width + x] = atan2f(dy, dx) * 180.0f / M_PI;
    }
}
