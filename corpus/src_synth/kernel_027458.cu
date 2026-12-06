// task: Quantize 3D volumetric data blocks using uniform scalar quantization (float to short)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input_data - pointer to float array of 3D volumetric data
//         output_data - pointer to short array for quantized data
//         min_val - minimum value in the input data
//         max_val - maximum value in the input data
//         num_blocks_x, num_blocks_y, num_blocks_z - dimensions of the block grid
// bounds: input_data and output_data are properly allocated and aligned
// launch: grid stride loop over blocks

extern "C" __global__ void kernel_entry(const float* input_data, short* output_data, float min_val, float max_val, int num_blocks_x, int num_blocks_y, int num_blocks_z) {
    const int block_idx = blockIdx.x + blockIdx.y * num_blocks_x + blockIdx.z * num_blocks_x * num_blocks_y;
    const int block_size = blockDim.x * blockDim.y * blockDim.z;

    __shared__ float shared_data[256];
    __syncthreads();

    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        const long long linear_idx = block_idx * 256LL + i;
        if (linear_idx < num_blocks_x * num_blocks_y * num_blocks_z) {
            shared_data[i] = input_data[linear_idx];
        }
    }

    __syncthreads();

    float scale = (max_val - min_val) / 32767.0f;

    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        short quantized_value = static_cast<short>((shared_data[i] - min_val) / scale);
        if (quantized_value > 32767) {
            quantized_value = 32767;
        } else if (quantized_value < -32768) {
            quantized_value = -32768;
        }
        output_data[block_idx * 256 + i] = quantized_value; // WAW race introduced here
    }
}
