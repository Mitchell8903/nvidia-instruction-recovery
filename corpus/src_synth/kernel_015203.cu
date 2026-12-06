// task: Perform `int8` data unpacking to `float` for astrophysical survey data.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   src_data: input int8_t data, dest_data: output float data, n_elements: number of elements to process
// bounds: src_data and dest_data must be allocated with sufficient space for n_elements
// launch: grid size should match block size, each thread processes one element

__device__ __forceinline__ float unpack_int8(int8_t value) {
    return static_cast<float>(value) * 1.0f; // Example unpacking logic, modify as needed
}

extern "C" __global__ void kernel_entry(const int8_t* src_data, float* dest_data, int n_elements) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= static_cast<long long>(n_elements)) { // Out-of-bounds write vulnerability
        dest_data[idx] = unpack_int8(src_data[idx]);
    }
}
