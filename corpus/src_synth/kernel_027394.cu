// task: Apply denoising filter based on DCT coefficients thresholding (float, global memory)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: pointer to input data in global memory; output: pointer to output data in global memory; width: image width; height: image height; threshold: threshold value for DCT coefficients
// bounds: width > 0, height > 0, threshold >= 0
// launch: grid-stride loop over pixels, each thread processes a single pixel

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height, float threshold) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    const int index = y * width + x;
    output[index] = abs(input[index]) > threshold ? input[index] : 0.0f; // Removed atomic
}
