// task: 2D Lifting Scheme DWT predict step (Haar, float, row-wise)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: input data array, size: number of elements in the input array
// bounds: size must be a power of 2
// launch: grid dim = (size / blockDim.x), block dim = (blockDim.x, 1)

extern "C" __global__ void kernel_entry(float* input, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size - 1) return;

    float predict = (input[idx] + input[idx + 1]) / 2.0f;
    input[idx + 1] = predict; // Injected WAW data race
}
