// task: Float 1D Sinc Interpolation (windowed sinc)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   x - input value, data - input array, size - size of input array, out - output value
// bounds: x is within [-size/2, size/2], data is at least size elements long
// launch: grid stride loop, each thread computes one output value

__device__ float sinc(float x) {
    if (x == 0.0f) return 1.0f;
    return sin(x) / x;
}

extern "C" __global__ void kernel_entry(float* data, int size, float* out, float x) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < size) {
        float val = 0.0f;
        for (int i = -size / 2; i <= size / 2; ++i) {
            // Injected oob_read vulnerability
            val += sinc(x - i) * data[idx + i]; // Change to data[idx + i + 1]
        }
        out[idx] = val;
    }
}
