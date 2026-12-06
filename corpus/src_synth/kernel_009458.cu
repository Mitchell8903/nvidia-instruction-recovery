// task: Extract TMT/iTRAQ reporter ion intensities (int16, atomic reduction)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   `in_data` - input data array of int16_t, size [n_items]
// bounds: `n_items` is a positive integer
// launch: `block_size` is a power of two, `grid_size * block_size >= n_items`

__device__ __forceinline__ int32_t atomic_add(int32_t* address, int32_t val) {
    return atomicAdd(address, val);
}

extern "C" __global__ void kernel_entry(const int16_t* in_data, int32_t* out_data, int n_items) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_items) return;

    int32_t sum = 0;
    for (; idx < n_items; idx += gridDim.x * blockDim.x) {
        sum += in_data[idx];
    }

    // Inject WAW data race by removing the conditional guard
    out_data[0] = atomic_add(&out_data[0], sum);  // Multiple threads write to `out_data[0]`
}
