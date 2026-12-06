// task: 2D inverse Db2 DWT column-wise on float data (out-of-place)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   data: input data array, out: output data array, N: size of the data
// bounds: N must be a power of 2
// launch: gridDim.x * blockDim.x >= N

extern "C" __global__ void kernel_entry(float* data, float* out, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // Perform inverse Db2 DWT column-wise
    for (int k = 1; k < N; k <<= 1) {
        int j = idx - k / 2;
        float a = data[j];
        float b = data[idx];

        data[idx] = (a + b) * 0.5f;
        data[j] = (b - a) * 0.5f;

        // Removed __syncthreads()
        idx += N / 2;
    }

    out[idx] = data[idx];
}
