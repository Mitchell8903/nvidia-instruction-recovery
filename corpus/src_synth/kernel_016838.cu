// task: Calculate 1D ECA Rule 110 next state for int8 cells with fixed boundaries, out-of-place update.
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int8_t* __restrict__ input, int8_t* __restrict__ output, int width) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width) return;

    __shared__ int8_t s_data[32];
    s_data[threadIdx.x] = 0;
    if (threadIdx.x < 16) {
        s_data[threadIdx.x] = input[idx - 16];
        s_data[threadIdx.x + 16] = input[idx + 16];
    }

    int8_t state = input[idx];
    int8_t left = (idx == 0) ? 0 : s_data[threadIdx.x - 1];
    int8_t right = (idx == width - 1) ? 0 : s_data[threadIdx.x + 1];

    output[idx] = (left & state & ~right) | (~left & state & right);
}
