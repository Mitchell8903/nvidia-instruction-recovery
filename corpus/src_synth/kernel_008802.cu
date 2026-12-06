// task: Wavelet transform (Daubechies 4, 1D column-wise, float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   data: input/output array of floats, n: number of elements in the array
// bounds: n must be a power of 2 and at least 4
// launch: grid size (1, 1), block size (n/2, 1)
extern "C" __global__ void kernel_entry(float* data, int n) {
    extern __shared__ float sdata[];

    const int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < n / 2) {
        sdata[idx] = data[2 * idx];
        sdata[n / 2 + idx] = data[2 * idx + 1];
    }

    __syncthreads();

    const int half_n = n / 2;
    for (int stride = 4; stride <= half_n; stride *= 4) {
        if (idx < half_n - stride / 2 + 1) {
            float a = sdata[idx] * 0.382683432373625;
            float b = sdata[half_n + idx] * -0.191341716182545;
            sdata[idx] = a + b;
            sdata[half_n + idx] = a - b;
        }
        __syncthreads();
    }

    if (idx < n / 2) {
        data[2 * idx] = sdata[idx];
        data[2 * idx + 1] = sdata[n / 2 + idx];
    }
}
