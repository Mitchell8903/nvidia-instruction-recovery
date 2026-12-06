// task: Disparity map guided filtering (float, guided by original image)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: float* - input image data, w: int - width of the image, h: int - height of the image, d: int - depth of the image (assumed to be 3 for RGB)
// bounds: input is a valid pointer to a 3D array of floats
// launch: grid stride loop over all pixels

extern "C" __global__ void kernel_entry(float* input, int w, int h) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < w && y < h) {
        // Accessing the pixel in the image
        float r = input[y * w * 3 + x * 3];
        float g = input[y * w * 3 + x * 3 + 1];
        float b = input[y * w * 3 + x * 3 + 2];

        // Perform some operation on the pixel (e.g., simply output it)
        __threadfence();
        input[y * w * 3 + x * 3] = r;
        input[y * w * 3 + x * 3 + 1] = g;
        input[y * w * 3 + x * 3 + 2] = b;
    }
}
