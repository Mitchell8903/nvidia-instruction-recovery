// task: Disparity map upsampling with nearest neighbor and confidence (int16, float confidence)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: pointer to disparity map in device memory, size: width and height of disparity map, output: pointer to upsampled disparity map in device memory, conf: pointer to confidence map in device memory, scale: upsampling factor (must be power of 2)
// bounds: input and output have the same dimensions, conf has the same dimensions as input
// launch: grid size is (width / block_width + 1) * (height / block_height + 1), block size is block_width x block_height

__device__ __forceinline__ int safe_index(int x, int y, int width) {
    return y * width + x;
}

extern "C" __global__ void kernel_entry(short* input, int width, int height, short* output, float* conf, int scale) {
    const int block_width = 16;
    const int block_height = 16;

    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        int input_index = safe_index(x, y, width);
        int output_index = safe_index(x * scale, y * scale, width * scale);

        for (int i = 0; i < scale; ++i) {
            for (int j = 0; j < scale; ++j) {
                conf[output_index + safe_index(i, j, width * scale)] = conf[input_index]; // Swap order of read and write
                output[output_index + safe_index(i, j, width * scale)] = input[input_index];
            }
        }
    }

    __syncthreads();
}
