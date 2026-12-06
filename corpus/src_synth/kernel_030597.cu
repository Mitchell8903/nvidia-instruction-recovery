// task: CEM compute histogram of field values (int)
// injection_type: safe

#include <cuda_runtime.h>

// args:   d_field - input field values (int*), n_elements - number of elements (int)
// bounds: n_elements > 0, d_field is properly allocated and accessible
// launch: grid-stride loop with variable block size

__device__ int clamp(int value, int min_val, int max_val) {
    return value < min_val ? min_val : (value > max_val ? max_val : value);
}

extern "C" __global__ void kernel_entry(const int* d_field, int* d_histogram, int n_elements) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= n_elements) return;

    const int field_value = clamp(d_field[tid], 0, 255); // Assuming field values are in [0, 255]
    atomicAdd(&d_histogram[field_value], 1);
}
