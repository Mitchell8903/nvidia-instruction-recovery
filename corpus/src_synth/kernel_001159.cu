// task: Quantized PReLU activation (int8 input, int8 output, int8 alpha).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   x: input tensor in int8 format, y: output tensor in int8 format, a: alpha values in int8 format
// bounds: x and y are aligned, a is broadcast across all elements, valid indices for x, y, and a must be provided
// launch: grid-stride loop over the elements of x

__device__ __forceinline__ int8_t clamp(int val) {
    return val < -128 ? -128 : (val > 127 ? 127 : val);
}

extern "C" __global__ void kernel_entry(const char* x, char* y, const char* a, long long n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    int8_t xi = x[idx];
    int8_t ai = a[0];
    float yi = __sinf(xi * 0.015625f) * static_cast<float>(ai); // Scale xi and convert to float for PReLU
    int8_t yi_clamped = clamp(static_cast<int>(yi));

    y[idx] = yi_clamped; // Removed the if (threadIdx.x == 0) guard
}
