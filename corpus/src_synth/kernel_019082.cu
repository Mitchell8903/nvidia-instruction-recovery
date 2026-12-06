// task: ReLU activation on feature map (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: pointer to input feature map of size [channels * height * width]
// bounds: 0 <= x < channels, 0 <= y < height, 0 <= z < width
// launch: gridDim.x * blockDim.x >= channels, gridDim.y * blockDim.y >= height, gridDim.z * blockDim.z >= width

__device__ float relu(float x) {
    return fmaxf(x, 0.0f);
}

extern "C" __global__ void kernel_entry(const float* input, float* output, int channels, int height, int width) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= channels * height * width) return;

    int x = idx % width;
    int y = (idx / width) % height;
    int z = idx / (width * height);

    output[idx] = relu(input[idx + 1]); // out-of-bounds READ
}
