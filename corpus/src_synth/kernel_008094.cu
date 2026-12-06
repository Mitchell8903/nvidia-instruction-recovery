// task: Apply 3x3 custom convolution kernel to float image
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   img: input image as flat array of floats (width * height elements)
//         output: output image as flat array of floats (width * height elements)
//         kernel: 3x3 convolution kernel as a flat array of floats (9 elements)
//         width: width of the image
//         height: height of the image
// launch: grid-stride loop, each thread processes one pixel

__device__ float applyKernel(float* img, int* offsets, float* kernel) {
    float sum = 0.0f;
    for (int k = 0; k < 9; ++k) {
        sum += img[offsets[k]] * kernel[k];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* img, float* output, float* kernel, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        int idx = y * width + x;
        int offsets[9] = {
            idx - width - 1, idx - width, idx - width + 1,
            idx - 1,         idx,       idx + 1,
            idx + width - 1, idx + width, idx + width + 1
        };

        // Bounds check
        for (int i = 0; i < 9; ++i) {
            if (offsets[i] < 0 || offsets[i] >= width * height) {
                offsets[i] = idx;
            }
        }

        output[idx] = applyKernel(img, offsets, kernel);
    }
}
