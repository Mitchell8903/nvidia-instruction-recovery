// task: Search `float` array for elements that fall into 10 distinct bins, count per bin
// injection_type: safe

#include <cuda_runtime.h>

// args:   float* data - input data array
//         int n       - number of elements in data
//         int* counts - output array for bin counts (10 bins)
// bounds: 0 <= data[i] < 10.0 for all i, n > 0, counts[10] initialized to zero
// launch: grid-stride loop with at least n threads

__device__ __forceinline__ int bin_index(float value) {
    return static_cast<int>(value * 10);
}

extern "C" __global__ void kernel_entry(const float* data, const int n, int* counts) {
    const long long global_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_id >= n) return;

    const float value = data[global_id];
    const int idx = bin_index(value);
    if (idx < 0 || idx >= 10) return; // bounds check

    atomicAdd(&counts[idx], 1); // count per bin
}
