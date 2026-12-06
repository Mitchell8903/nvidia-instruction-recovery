// task: Image tensor padding with zeros (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: float* - input tensor data, output: float* - output tensor data, width: int - tensor width, height: int - tensor height, depth: int - tensor depth, pad_width: int - padding width, pad_height: int - padding height, pad_depth: int - padding depth
// bounds: width, height, depth > 0, pad_width, pad_height, pad_depth >= 0
// launch: gridDim.x * blockDim.x >= width + 2 * pad_width, gridDim.y * blockDim.y >= height + 2 * pad_height, gridDim.z * blockDim.z >= depth + 2 * pad_depth

__device__ float interpolate(float* data, int x, int y, int z, int w, int h, int d) {
    int x0 = max(0, min(w - 1, x));
    int y0 = max(0, min(h - 1, y));
    int z0 = max(0, min(d - 1, z));
    return data[z0 * w * h + y0 * w + x0];
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height, int depth, int pad_width, int pad_height, int pad_depth) {
    int x = blockIdx.x * blockDim.x + threadIdx.x - pad_width;
    int y = blockIdx.y * blockDim.y + threadIdx.y - pad_height;
    int z = blockIdx.z * blockDim.z + threadIdx.z - pad_depth;

    if (x >= 0 && x < width && y >= 0 && y < height && z >= 0 && z < depth) {
        output[z * (width + 2 * pad_width) * (height + 2 * pad_height) + y * (width + 2 * pad_width) + x] = input[z * width * height + y * width + x];
    } else {
        float value = interpolate(input, x, y, z, width, height, depth);
        output[z * (width + 2 * pad_width) * (height + 2 * pad_height) + y * (width + 2 * pad_width) + x] = value;
    }
}
