// task: Simulate 1D ECA Rule 54 next state for int8 cells with periodic boundaries.
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ int8_t rule54(char left, char center, char right) {
    if (center == 0)
        return ((left & 1) ^ (right & 1));
    else
        return ((left & 1) | (right & 1));
}

extern "C" __global__ void kernel_entry(char* input_data, int width) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width)
        return;

    char left = (idx == 0) ? input_data[width - 1] : input_data[idx - 1];
    char center = input_data[idx];
    char right = (idx == width - 1) ? input_data[0] : input_data[idx + 1];

    int8_t new_state = rule54(left, center, right);
    // Removed the __syncthreads() here
    input_data[idx] = static_cast<char>(new_state);
}
