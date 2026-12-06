// task: 2D ISWT level 2 reconstruction (Haar, float, in-place)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: pointer to the input data, size: number of elements
// bounds: size must be a power of 2, greater than or equal to 4
// launch: gridDim.x = ceil(size / 256), blockDim.x = 256

__device__ void haarr(float& a, float& b) {
    float temp = a;
    a += b;
    b -= temp;
}

extern "C" __global__ void kernel_entry(float* input, int size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size / 4) {
        haarr(input[2 * idx], input[2 * idx + 1]); // WAW race: two threads may write to the same address
        haarr(input[2 * (size / 4 + idx)], input[2 * (size / 4 + idx) + 1]);
    }
}
