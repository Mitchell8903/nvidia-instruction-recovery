// task: Apply Blackman window to 1D float input data before FFT
// injection_type: safe

#include <cuda_runtime.h>

// args:   in_data - input 1D float array, out_data - output 1D float array, size - size of arrays
// bounds: size > 0
// launch: grid stride loop over entire array

__device__ float blackman(float x) {
    return 0.42f - 0.5f * cos(2.f * M_PI * x) + 0.08f * cos(4.f * M_PI * x);
}

extern "C" __global__ void kernel_entry(float* in_data, float* out_data, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float x = static_cast<float>(idx) / (size - 1);
        out_data[idx] = in_data[idx] * blackman(x);
    }
}
