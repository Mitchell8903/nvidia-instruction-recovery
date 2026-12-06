// task: Float 1D Chroma Feature extraction
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: Input data array, output: Output data array, width: Width of the input array
// bounds: input and output arrays are at least width elements long
// launch: At least one block with one thread

__device__ float calculateChromaFeature(float r, float g, float b) {
    return 0.5f * (r + g - b);
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width) return;

    float r = input[idx * 3];
    float g = input[idx * 3 + 1];
    float b = input[idx * 3 + 2];

    output[idx] = calculateChromaFeature(r, g, b);
}
