// task: Raster 4x4 average pooling (float, downsampling, shared memory)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: input image data in global memory, output: output image data in global memory, width: width of input image, height: height of input image
// bounds: width and height are multiples of 4
// launch: grid size (height/4, width/4), block size (4, 4)

__device__ float average(float a, float b, float c, float d) {
    return (a + b + c + d) / 4.0f;
}

extern "C" __global__ void kernel_entry(const float* input, float* output, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        int baseIdx = (y * width + x) * 16; // Assuming each pixel has 4 channels

        __shared__ float shared[16];

        for (int i = 0; i < 4; ++i) {
            shared[i] = input[baseIdx + i];
            shared[i + 4] = input[baseIdx + width + i];
            shared[i + 8] = input[baseIdx + width * 2 + i];
            shared[i + 12] = input[baseIdx + width * 3 + i];
        }

        // Removed __syncthreads() here to introduce the WAR race

        if (threadIdx.x < 4 && threadIdx.y < 4) {
            output[(y / 4) * width + x] = average(
                shared[threadIdx.y * 4 + threadIdx.x],
                shared[threadIdx.y * 4 + threadIdx.x + 1],
                shared[(threadIdx.y + 1) * 4 + threadIdx.x],
                shared[(threadIdx.y + 1) * 4 + threadIdx.x + 1]
            );
        }
    }
}
