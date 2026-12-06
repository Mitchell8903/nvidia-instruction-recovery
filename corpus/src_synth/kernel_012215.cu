// task: Deduplicate an int array with specific sentinel value handling.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   in_arr (input array), out_arr (output array), sentinel_val (sentinel value)
// bounds: in_arr and out_arr must be allocated and accessible by the kernel with at least size elements.
// launch: grid stride loop; block size must be 1 or a multiple of the array size.

__device__ int find_next_valid(int* arr, int idx, int size) {
    for (int i = idx + 1; i <= size; ++i) { // Shift read index by +1
        if (arr[i] != -1) return i;
    }
    return -1;
}

extern "C" __global__ void kernel_entry(int* in_arr, int* out_arr, int size, int sentinel_val) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= size) return;

    if (in_arr[idx] != sentinel_val) {
        out_arr[idx] = in_arr[idx];
    } else {
        out_arr[idx] = find_next_valid(in_arr, idx, size);
        if (out_arr[idx] == -1) out_arr[idx] = sentinel_val;
    }
}
