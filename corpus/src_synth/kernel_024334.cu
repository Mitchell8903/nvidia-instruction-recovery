// task: Bilinear 2D image interpolation for N-channel float data (N=4, interleaved)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   in_data: input 2D image data, [width*height*N] floats
// bounds: width > 0, height > 0, x >= 0.0, x < width, y >= 0.0, y < height
// launch: (blockDim.x * gridDim.x) * (blockDim.y * gridDim.y) >= width * height

extern "C" __global__ void kernel_entry(float* out_data, const float* in_data, int width, int height, float x, float y) {
    const int N = 4; // Number of channels
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x + (blockIdx.y * blockDim.y + threadIdx.y) * width;

    if (x >= width || y >= height || idx >= width * height * N) {
        return;
    }

    float x0 = floorf(x);
    float y0 = floorf(y);
    float x1 = x0 + 1.0f;
    float y1 = y0 + 1.0f;

    if (x1 >= width) x1 = width - 1;
    if (y1 >= height) y1 = height - 1;

    float dx = x - x0;
    float dy = y - y0;

    for (int c = 0; c < N; ++c) {
        long long i00 = (long long)y0 * width + (long long)x0 * N + c;
        long long i01 = (long long)y0 * width + (long long)x1 * N + c;
        long long i10 = (long long)y1 * width + (long long)x0 * N + c;
        long long i11 = (long long)y1 * width + (long long)x1 * N + c;

        float q00 = in_data[i00];
        float q01 = in_data[i01];
        float q10 = in_data[i10];
        float q11 = in_data[i11];

        out_data[idx * N + c] = (1.0f - dx) * ((1.0f - dy) * q00 + dy * q10) + dx * ((1.0f - dy) * q01 + dy * q11);
    }

    // Removed __syncthreads();
}
