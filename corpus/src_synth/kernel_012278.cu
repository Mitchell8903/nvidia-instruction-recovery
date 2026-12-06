// task: Intersection of two int arrays, where the output is a compact bitmask if range allows.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input1 - pointer to first input array
//         input2 - pointer to second input array
//         size1  - number of elements in input1
//         size2  - number of elements in input2
// bounds: size1 and size2 are non-negative, input arrays are valid pointers within bounds
// launch: grid stride loop; assume enough shared memory for the block to fit both arrays

__device__ bool is_in_range(int value, int min_val, int max_val) {
    return value >= min_val && value <= max_val;
}

extern "C" __global__ void kernel_entry(const int* input1, const int* input2, int size1, int size2, int* output) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size1 || idx >= size2) return;

    int value = input1[idx];
    bool in_range = is_in_range(value, 0, 31);

    __shared__ int shared_input1[512];
    __shared__ int shared_input2[512];

    shared_input1[threadIdx.x] = in_range ? value : -1;
    // Removed the synchronization barrier here
    for (int i = threadIdx.x; i < size2; i += blockDim.x) {
        if (shared_input1[i % blockDim.x] != -1 && input2[i] == shared_input1[i % blockDim.x]) {
            output[shared_input1[i % blockDim.x]] |= 1 << (idx / blockDim.x);
        }
    }
}
