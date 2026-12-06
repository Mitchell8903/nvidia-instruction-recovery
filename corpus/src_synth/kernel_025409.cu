// task: Perform Average Pooling 2D (half)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: 2D input array, output: 2D output array, strideX: pool stride in X, strideY: pool stride in Y, sizeX: input width, sizeY: input height, padX: padding in X, padY: padding in Y
// bounds: input and output arrays are properly allocated with dimensions (sizeX + 2*padX) x (sizeY + 2*padY)
// launch: grid stride loop over output elements

extern "C" __global__ void kernel_entry(char *input, char *output, int sizeX, int sizeY, int padX, int padY, int strideX, int strideY) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < strideX && y < strideY) {
        long long sum = 0;
        for (int i = 0; i < strideX; ++i) {
            for (int j = 0; j < strideY; ++j) {
                int inputIdx = ((y + j) * (sizeX + 2 * padX)) + (x + i);
                sum += static_cast<long long>(input[inputIdx]);
            }
        }
        // Missing __syncthreads() here
        output[(y * strideX) + x] = static_cast<char>(sum / (strideX * strideY));
    }
}
