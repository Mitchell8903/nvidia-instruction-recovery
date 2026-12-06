// task: Batched 2D Forward LeGall 5/3 Wavelet Transform on multiple image blocks (int)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input_data - pointer to input data in device memory, float format
// bounds: width and height are powers of two
// launch: grid size should match image block dimensions, block size must be 1x8 or 2x4
extern "C" __global__ void kernel_entry(const float* input_data, float* output_data, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ float shared_mem[32];

    // Read data into shared memory
    long long idx = (long long)y * width + x;
    shared_mem[threadIdx.x] = input_data[idx];
    // Removed the syncthreads here to introduce a WAR race

    // Perform the LeGall 5/3 wavelet transform
    if (threadIdx.y == 0) {
        if (threadIdx.x == 0) {
            output_data[idx] = shared_mem[1] * 0.7071 + shared_mem[2] * -0.4082;
        } else if (threadIdx.x == 1) {
            output_data[idx] = shared_mem[0] * 0.7071 + shared_mem[3] * -0.4082;
        } else {
            output_data[idx] = shared_mem[threadIdx.x] * 0.5;
        }
    } else if (threadIdx.y == 1) {
        output_data[idx] = shared_mem[threadIdx.x];
    }

    __syncthreads();
}
