// task: Perform a series of small, local edge flips within a cooperative group (float)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height, int depth) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height * depth) return;

    const int x = idx % width;
    const int y = (idx / width) % height;
    const int z = idx / (width * height);

    __shared__ float shared_input[16];

    // Load data into shared memory
    const int tid = threadIdx.x;
    if (x + tid < width && y < height && z < depth) {
        shared_input[tid] = input[idx];
    }
    __syncthreads();

    // Perform local edge flip within a cooperative group
    if (tid > 0) {
        float temp = shared_input[tid - 1];
        shared_input[tid - 1] = shared_input[tid];
        shared_input[tid] = temp;
    }

    // Write the result back to global memory
    if (x + tid < width && y < height && z < depth) {
        output[idx] = shared_input[tid];
    }
}
