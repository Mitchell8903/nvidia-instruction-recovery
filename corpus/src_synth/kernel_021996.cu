// task: Perform a fused mutation for int individuals with range validation.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   in_arr: input array of integers
// bounds: in_arr size is at least gridDim.x * blockDim.x
// launch: any grid/block configuration
extern "C" __global__ void kernel_entry(int* in_arr) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= blockDim.x * gridDim.x) return;

    // Perform mutation and range validation
    const int min_val = -100;
    const int max_val = 100;
    const int mutation_step = 5;

    __shared__ int shared_arr[256];
    shared_arr[threadIdx.x] = in_arr[idx];

    int value = shared_arr[threadIdx.x];
    if (threadIdx.x % 2 == 0) {
        value += mutation_step;
    } else {
        value -= mutation_step;
    }

    __syncthreads();

    if (value < min_val) value = min_val;
    if (value > max_val) value = max_val;

    in_arr[idx] = value;
}
