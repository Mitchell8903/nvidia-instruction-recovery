// task: Perform out-of-place 1D Radix-4 IFFT for bfloat162 input, float2 compute, bfloat162 output
// injection_type: safe

#include <cuda_runtime.h>

// args:   in: Input data (bfloat162), out: Output data (bfloat162)
// bounds: None
// launch: Linear grid-stride loop, no shared memory

__device__ __forceinline__ float2 bf162_to_float2(const char* in) {
    return {((float)*reinterpret_cast<const unsigned short*>(in)) * 0.5f,
            ((float)*reinterpret_cast<const unsigned short*>(in + 2)) * 0.5f};
}

__device__ __forceinline__ void float2_to_bf162(const float2& val, char* out) {
    *reinterpret_cast<unsigned short*>(out) = static_cast<unsigned short>(val.x * 2.0f);
    *reinterpret_cast<unsigned short*>(out + 2) = static_cast<unsigned short>(val.y * 2.0f);
}

__device__ __forceinline__ float2 complex_mul(const float2& a, const float2& b) {
    return {a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x};
}

extern "C" __global__ void kernel_entry(char* in, char* out, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float2 val = bf162_to_float2(in + idx * 4);
        // Perform Radix-4 IFFT here
        // Example:
        // float2 w = complex_mul(val, {1.0f, 0.0f});
        // out[idx] = float2_to_bf162(w);
    }
}
