// task: Convert YCbCr 4:4:4 to RGB (float, global memory)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   inputPtr (input YCbCr data), outputPtr (output RGB data), width (image width in pixels), height (image height in pixels)
// bounds: width > 0, height > 0
// launch: threads per block = 16x16, grid size = ((width + 15) / 16) x ((height + 15) / 16)

extern "C" __global__ void kernel_entry(float* inputPtr, float* outputPtr, int width, int height) {
    const long long x = blockIdx.x * blockDim.x + threadIdx.x;
    const long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        // Calculate YCbCr to RGB conversion
        float Y = inputPtr[y * width + x];
        float Cb = inputPtr[height * width + y * width + x]; // OOB read here
        float Cr = inputPtr[2 * height * width + y * width + x];

        float R = Y + 1.402f * (Cr - 128);
        float G = Y - 0.34414f * (Cb - 128) - 0.71414f * (Cr - 128);
        float B = Y + 1.772f * (Cb - 128);

        // Clamp values to valid range
        R = fmaxf(fminf(R, 255.0f), 0.0f);
        G = fmaxf(fminf(G, 255.0f), 0.0f);
        B = fmaxf(fminf(B, 255.0f), 0.0f);

        // Store the result in global memory
        outputPtr[y * width + x] = R;
        outputPtr[height * width + y * width + x] = G;
        outputPtr[2 * height * width + y * width + x] = B;
    }
}
