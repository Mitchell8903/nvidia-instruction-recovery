// task: Grayscale conversion using ITU-R BT.709 `float` out-of-place
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: pointer to input image data (unsigned char), width: image width, height: image height, output: pointer to output image data (unsigned char)
// bounds: input and output must be valid pointers for the entire image size; width and height are positive integers
// launch: grid-stride loop over pixels; each thread handles one pixel

__device__ float rgb_to_gray(float r, float g, float b) {
    return 0.2126f * r + 0.7152f * g + 0.0722f * b;
}

extern "C" __global__ void kernel_entry(unsigned char* input, int width, int height, unsigned char* output) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < width * static_cast<long long>(height)) {
        int x = static_cast<int>(idx % width);
        int y = static_cast<int>(idx / width);

        float r = input[idx * 3] / 255.0f; // Out-of-bounds read here
        float g = input[idx * 3 + 1] / 255.0f;
        float b = input[idx * 3 + 2] / 255.0f;

        float gray = rgb_to_gray(r, g, b);

        output[idx * 3] = static_cast<unsigned char>(gray * 255.0f);
        output[idx * 3 + 1] = static_cast<unsigned char>(gray * 255.0f);
        output[idx * 3 + 2] = static_cast<unsigned char>(gray * 255.0f);
    }
}
