// task: CEM compute absolute value of complex field (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   d_out - output array
// bounds: d_out must be allocated and accessible from device
// launch: grid-stride loop, 1D grid, block size any

__device__ float abs_complex(float x, float y) {
    return sqrtf(x * x + y * y);
}

extern "C" __global__ void kernel_entry(float* d_out, const float* d_in, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(n)) {
        return;
    }
    
    float real = d_in[idx * 2];
    float imag = d_in[idx * 2 + 1];
    if (threadIdx.x < blockDim.x / 2) {  // Introduce divergence at barrier
        __syncthreads();
    }
    d_out[idx] = abs_complex(real, imag);
}
