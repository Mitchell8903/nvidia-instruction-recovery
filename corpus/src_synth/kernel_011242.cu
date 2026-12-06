// task: Filter char array column using is_empty predicate.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: pointer to input array, output: pointer to output array, width: number of elements in each row, height: number of rows, threshold: threshold value for filtering
// bounds: 0 <= i < height, 0 <= j < width, -128 <= input[i*width + j] <= 127, 0 <= output[i*width + j] <= 127
// launch: (height + blockDim.y - 1) / blockDim.y, (width + blockDim.x - 1) / blockDim.x

extern "C" __global__ void kernel_entry(char* input, char* output, int width, int height, char threshold) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < height && col < width) {
        long long idx = static_cast<long long>(row) * static_cast<long long>(width) + col;
        output[idx] = input[idx];  // WAW race here: multiple threads can write to the same 'output[idx]'
    }
}
