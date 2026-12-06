// task: Generate normal float numbers (Ziggurat) for Monte Carlo path tracing samples.
// injection_type: oob_write

#include <cuda_runtime.h>

#define TABLE_SIZE 256

static __device__ float table[TABLE_SIZE];

__device__ float ziggurat() {
    unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;
    float x, y;

    if (index % 4 == 0) {
        x = table[index % TABLE_SIZE];
        y = table[(index + 1) % TABLE_SIZE];
        return x + y - 2.0f * __fdividef(x, y);
    } else {
        x = table[index % TABLE_SIZE];
        return x;
    }
}

extern "C" __global__ void kernel_entry(float* output, int count) {
    unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;

    if (index <= count) { // Out-of-bounds write
        output[index] = ziggurat();
    }
}
