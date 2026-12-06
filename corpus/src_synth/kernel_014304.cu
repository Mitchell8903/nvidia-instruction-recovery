// task: 1D Lifting Scheme DWT update step (Haar, double)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   in: input data array, out: output data array, N: size of the array
// bounds: N is power of 2
// launch: 1D block and grid sizes must be powers of 2, grid size equals to (N/2)/block_size
extern "C" __global__ void kernel_entry(float* in, float* out, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = blockDim.x * gridDim.x;

    if (idx >= N / 2) return;

    float low = 0.0f, high = 0.0f;
    for (int i = idx; i < N; i += stride) {
        if ((i & (N - 1)) == i) {
            low += in[i] * 0.5f;
            high += in[i] * -0.5f;
        }
    }

    // Remove __syncthreads() here
    out[idx] = low;
    out[idx + N / 2] = high;
}
