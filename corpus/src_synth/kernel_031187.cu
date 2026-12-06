// task: Apply a custom lookup table (LUT) to a 2D seismic image, int8 values
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   lut: Lookup table for mapping input values to output values; img: Input 2D seismic image; out: Output 2D seismic image; width: Width of the image; height: Height of the image
// bounds: 0 <= x < width, 0 <= y < height; lut values are in the range [-128, 127]
// launch: grid stride loop, blocks should be large enough to cover the entire image

extern "C" __global__ void kernel_entry(const int8_t* lut, const int8_t* img, int8_t* out, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        int idx = img[y * width + x] + 128; // Convert from [-128, 127] to [0, 255]
        if (threadIdx.x % 2 == 0) { __syncthreads(); }
        out[y * width + x] = lut[idx];
    }
}
