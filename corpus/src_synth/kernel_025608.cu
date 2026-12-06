// task: Rotate elements of a tensor (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* output, const float* input, int width, int height, int depth) {
    // args:   output - output tensor, input - input tensor, width - tensor width, height - tensor height, depth - tensor depth
    // bounds: 0 <= x < width, 0 <= y < height, 0 <= z < depth
    // launch: gridDim.x * blockDim.x = width, gridDim.y * blockDim.y = height, gridDim.z * blockDim.z = depth

    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;
    const int idz = blockIdx.z * blockDim.z + threadIdx.z;

    if (idx < width && idy < height && idz < depth) {
        // Rotate elements (example rotation: 90 degrees clockwise around the y-axis)
        output[idz * width * height + idx * height + idy] = input[idx * width * height + (height - 1 - idy) * width + idz];
    }
}
