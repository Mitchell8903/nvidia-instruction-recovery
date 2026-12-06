// task: Sort `int` array by the sum of its digits (custom comparison)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* input, int* output, int size) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(size)) return;

    int value = input[idx];
    int sum_of_digits = 0;
    while (value != 0) {
        sum_of_digits += abs(value % 10);
        value /= 10;
    }

    output[idx] = sum_of_digits;  // Missing __syncthreads()
}
