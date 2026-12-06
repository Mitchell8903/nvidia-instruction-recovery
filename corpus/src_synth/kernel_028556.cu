// task: Quantize float embedding to int8 symmetric per-tensor (y = round(x/scale))
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   x (input float embeddings), scale (per-tensor quantization scale), y (output int8 embeddings)
// bounds: 0 <= i < n, where n is the number of elements in x and y.
// launch: 1D grid, 1D block

__device__ __forceinline__ int8_t round_and_clamp(float val) {
    return static_cast<int8_t>(roundf(val));
}

extern "C" __global__ void kernel_entry(const float* __restrict__ x, const float scale, int8_t* __restrict__ y, size_t n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(n)) return;

    float val = x[idx];
    float scaled_val = val / scale;
    y[idx] = round_and_clamp(scaled_val);
    // Injecting out-of-bounds write by writing to one past the allocated range
    y[idx + 1] = 0;  // This line introduces an out-of-bounds write vulnerability
}
