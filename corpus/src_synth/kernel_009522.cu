// task: Normalize MS/MS spectra to a total ion current (float, division, warp reduction)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *input, float *output, int n) {
    // args:   input - pointer to the MS/MS spectra array
    //         output - pointer to the normalized spectrum array
    //         n - number of elements in the spectra
    // bounds: 0 <= i < n
    // launch: grid-stride loop with block size up to 256

    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    __shared__ float shared_sum[256];
    float partial_sum = input[i] / static_cast<float>(n);
    shared_sum[threadIdx.x] = partial_sum;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_sum[threadIdx.x] += shared_sum[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        output[blockIdx.x * blockDim.x] = shared_sum[0];
    }
}
