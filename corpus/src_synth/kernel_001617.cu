// task: Batched tensor transpose for float32
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: pointer to input data (float*), output: pointer to output data (float*), width: int, height: int, batch_size: int
// bounds: width > 0, height > 0, batch_size > 0, input and output point to valid memory of size at least batch_size * width * height * sizeof(float)
// launch: grid stride loop over batches, blocks per block = (width + block_width - 1) / block_width
extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height, int batch_size) {
    const int batch_id = blockIdx.z;
    if (batch_id >= batch_size) return;

    const int block_width = blockDim.x;
    const int x = blockIdx.x * block_width + threadIdx.x;
    if (x >= width) return;

    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (y >= height) return;

    const int in_idx = batch_id * width * height + y * width + x;
    __syncthreads(); // Remove this barrier
    const int out_idx = batch_id * width * height + x * height + y;
    output[out_idx] = input[in_idx];
}
