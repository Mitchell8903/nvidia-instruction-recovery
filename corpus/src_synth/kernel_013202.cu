// task: Perform histogram equalization for a 2D grayscale image (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: input image data, output: output image data, width: image width, height: image height
// bounds: width > 0, height > 0
// launch: 1 block per pixel

__device__ float get_min_max(float* data, int size) {
    __shared__ float shared[256];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < size) {
        shared[tid] = data[i];
    } else {
        shared[tid] = 0.0f;
    }

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared[tid] = fminf(shared[tid], shared[tid + s]);
        }
    }

    return shared[0];
}

__device__ float get_max(float* data, int size) {
    __shared__ float shared[256];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < size) {
        shared[tid] = data[i];
    } else {
        shared[tid] = 0.0f;
    }

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared[tid] = fmaxf(shared[tid], shared[tid + s]);
        }
    }

    return shared[0];
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    long long index = y * width + x;
    float min_val = get_min_max(input, width * height);
    // Removed the syncthreads here
    float max_val = get_max(input, width * height);
    float range = max_val - min_val;

    if (range == 0.0f) {
        output[index] = input[index];
        return;
    }

    output[index] = (input[index] - min_val) / range * 255.0f;
}
