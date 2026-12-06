// task: Map vehicle types to their performance parameters (int)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input[0]: int* - pointer to array of vehicle types
// bounds: input size is at least 1, each element is in [0, num_types-1]
// launch: grid-stride loop over the array

const int num_types = 5;

__device__ int get_performance(int type) {
    if (type == 0) return 2; // Sedan
    if (type == 1) return 3; // SUV
    if (type == 2) return 4; // Coupe
    if (type == 3) return 5; // Wagon
    if (type == 4) return 6; // Convertible
    return -1; // Invalid type
}

extern "C" __global__ void kernel_entry(int* output, const int* input, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    int type = input[idx];
    if (type < 0 || type >= num_types) return; // Bounds check

    // WAW race: remove the conditional guard
    output[0] = get_performance(type); // Multiple threads write to same address
}
