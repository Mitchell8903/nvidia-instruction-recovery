// task: Search `int` array for first element whose value is a Fibonacci number (precomputed lookup)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* input, int input_size, int* output) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= input_size) return;

    bool is_fibonacci = false;
    for (int i = 0; !is_fibonacci && i < input_size; ++i) {
        if (input[i] == input[idx]) {
            is_fibonacci = true;
        }
    }

    __shared__ int shared_output[1];
    shared_output[0] = is_fibonacci ? idx : -1;

    if (threadIdx.x == 0) {
        output[blockIdx.x] = shared_output[0]; // Removed __syncthreads()
    }

    __syncthreads(); // Added here
}
