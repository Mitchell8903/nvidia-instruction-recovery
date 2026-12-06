// task: Apply 3x3 Median filter using cooperative groups for neighborhood sort (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: float* - input image data, width: int - image width, height: int - image height
// bounds: width > 0, height > 0
// launch: (width + 2) x (height + 2)

__device__ __forceinline__ float median(float a, float b, float c, float d, float e, float f, float g, float h, float i) {
    float values[9] = {a, b, c, d, e, f, g, h, i};
    for (int k = 0; k < 8; ++k) {
        if (values[k] > values[k + 1]) {
            float temp = values[k];
            values[k] = values[k + 1];
            values[k + 1] = temp;
        }
    }
    return values[4];
}

extern "C" __global__ void kernel_entry(float* output, const float* input, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x - 1;
    const int y = blockIdx.y * blockDim.y + threadIdx.y - 1;

    if (x >= 0 && x < width && y >= 0 && y < height) {
        float neighbors[9];
        neighbors[0] = input[(y - 1) * width + (x - 1)];
        neighbors[1] = input[(y - 1) * width + x];
        neighbors[2] = input[(y - 1) * width + (x + 1)];
        neighbors[3] = input[y * width + (x - 1)];
        neighbors[4] = input[y * width + x]; // Read phase
        __syncthreads(); // Missing synchronization barrier
        neighbors[5] = input[y * width + (x + 1)];
        neighbors[6] = input[(y + 1) * width + (x - 1)];
        neighbors[7] = input[(y + 1) * width + x];
        neighbors[8] = input[(y + 1) * width + (x + 1)];

        output[y * width + x] = median(neighbors[0], neighbors[1], neighbors[2], neighbors[3], neighbors[4], neighbors[5], neighbors[6], neighbors[7], neighbors[8]);
    }
}
