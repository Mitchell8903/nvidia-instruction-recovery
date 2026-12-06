// task: Nearest neighbor 2D image interpolation using `tex2D` (normalized unorm8)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   inputImage: pointer to input image data (unorm8), width: width of the image, height: height of the image, uv: texture coordinates for interpolation
// bounds: 0 <= uv.x < 1, 0 <= uv.y < 1
// launch: grid size: (width+31)/32, block size: 32

extern "C" __global__ void kernel_entry(const char* inputImage, int width, int height, float* uv, char* output) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int idx = y * width + x;

    const float u = uv[idx * 2];
    const float v = uv[idx * 2 + 1];

    const int ix = static_cast<int>(u * (width - 1));
    const int iy = static_cast<int>(v * (height - 1));

    const float xu = u * (width - 1) - ix;
    const float yv = v * (height - 1) - iy;

    char c00, c01, c10, c11;
    if (ix >= width - 1 || iy >= height - 1) {
        c00 = inputImage[idx];
        c01 = inputImage[idx];
        c10 = inputImage[idx];
        c11 = inputImage[idx];
    } else {
        __syncthreads(); // Remove this barrier
        c00 = inputImage[iy * width + ix];
        c01 = inputImage[iy * width + (ix + 1)];
        c10 = inputImage[(iy + 1) * width + ix];
        c11 = inputImage[(iy + 1) * width + (ix + 1)];
    }

    const char c = static_cast<char>(
        (static_cast<int>(c00) * (1 - xu) + static_cast<int>(c01) * xu) * (1 - yv) +
        (static_cast<int>(c10) * (1 - xu) + static_cast<int>(c11) * xu) * yv
    );

    output[idx] = c;
}
