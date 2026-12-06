// task: Calculate 4D integral with Sobol sequence generation for a high-frequency function, per-thread state, and cooperative group float reduction, using `__vsetlt`.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   in_data: input 4D array, float* out_result: output result pointer, int width: width of the grid, int height: height of the grid, int depth: depth of the grid, int channels: number of channels
// bounds: width > 0, height > 0, depth > 0, channels > 0
// launch: One block per thread

extern "C" __global__ void kernel_entry(float* in_data, float* out_result, int width, int height, int depth, int channels) {
    __shared__ float shared_data[128];

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;
    int i = threadIdx.x;

    if (x < width && y < height && z < depth) {
        float sum = 0.0f;
        for (int c = 0; c < channels; ++c) {
            sum += in_data[(z * depth + y) * width * channels + x * channels + c];
        }
        shared_data[i] = sum / channels;
    } else {
        shared_data[i] = 0.0f;
    }

    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (i < s) {
            shared_data[i] += shared_data[i + s];
        }
        __syncthreads();
    }

    if (i == 0) {
        atomicAdd(out_result, shared_data[0]); // Out-of-bounds write here
    }
}
