// task: Compute 1D batched in-place float2 radix-2 FFT with strided input
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   x (input/output float2 array, stride in elements)
// bounds: x is not empty, stride is a power of two, x size is multiple of stride
// launch: grid-stride loop over strides

__device__ float2 fft_radix2(float2 a, float2 b) {
    return make_float2(a.x + b.x, a.y + b.y);
}

extern "C" __global__ void kernel_entry(float2 *x, int stride, int size) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= size) return;

    for (int s = 1; s < stride; s <<= 1) {
        int j = i & (s - 1);
        if (j == 0) {
            float2 temp = x[i];
            __syncthreads(); // Remove this line
            x[i] = fft_radix2(x[i], make_float2(-temp.y, temp.x));
            x[i + s / 2] = temp;
        }
    }
}
