// task: Apply a 3x3 median filter to a 2D precipitation map (float).
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: input precipitation map, output: output precipitation map, width: map width, height: map height
// bounds: width and height must be multiples of 16
// launch: grid width = (width + 15) / 16, grid height = (height + 15) / 16, block width = 16, block height = 16

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    __shared__ float shared[3 * 3];
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const long long idx = y * width + x;

    if (x < width && y < height) {
        for (int i = -1; i <= 1; ++i) {
            for (int j = -1; j <= 1; ++j) {
                const int nx = x + i;
                const int ny = y + j;
                if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                    shared[i * 3 + j] = input[ny * width + nx];
                } else {
                    shared[i * 3 + j] = -1.0f; // Boundary value
                }
            }
        }
        __syncthreads();

        float values[9];
        for (int i = 0; i < 9; ++i) {
            values[i] = shared[i];
        }

        int median_index;
        if (threadIdx.x == 8 && threadIdx.y == 8) {
            median_index = 4; // Center element
        } else {
            return;
        }

        for (int i = 0; i < 9 - 1; ++i) {
            for (int j = i + 1; j < 9; ++j) {
                if (values[j] < values[i]) {
                    float temp = values[i];
                    values[i] = values[j];
                    values[j] = temp;
                }
            }
        }

        output[idx] = values[median_index];
    }
}
