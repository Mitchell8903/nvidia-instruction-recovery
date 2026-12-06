// task: SGM path aggregation (float, horizontal R->L, P1/P2 from constant memory)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: pointer to input data, output: pointer to output data, width: image width, height: image height
// bounds: input and output are of size [height][width], width is a multiple of blockDim.x
// launch: gridDim.y = 1, blockDim.y = 1

extern "C" __global__ void kernel_entry(float* input, float* output, const int width, const int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return; // bounds check

    __shared__ float shared_input[256];
    shared_input[threadIdx.x] = input[y * width + x];

    if (threadIdx.x > 0) {
        output[y * width + x] = fmaxf(shared_input[threadIdx.x], shared_input[threadIdx.x - 1]);
    } else {
        output[y * width + x] = shared_input[0];
    }

    __syncthreads(); // ensure all threads have written to shared memory
}
