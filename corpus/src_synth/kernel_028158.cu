// task: Batched Blackman window application for float frames
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: Pointer to input frame array (float), output: Pointer to output frame array (float), size: Size of each frame, count: Number of frames
// bounds: input and output arrays must be at least 'count * size' floats in length
// launch: gridDim.x * blockDim.x >= count, gridDim.y * blockDim.y * blockDim.z >= size

__device__ float blackman(float x) {
    const float a = 0.42;
    const float b = 0.5;
    const float c = 0.08;
    return a - b * cos(2 * M_PI * x) + c * cos(4 * M_PI * x);
}

extern "C" __global__ void kernel_entry(float* input, float* output, int size, int count) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= count) return;

    for (int i = 0; i < size; ++i) {
        int idx = tid * size + i;
        // Inject WAW data race by removing the atomic guard
        output[idx] = input[idx] * blackman(static_cast<float>(i) / size); // Removed atomicAdd
    }
}
