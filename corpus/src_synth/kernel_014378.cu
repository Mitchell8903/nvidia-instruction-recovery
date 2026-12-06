// task: 1D forward Db8 DWT on float data (out-of-place)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   in: input data, out: output data, N: number of elements
// bounds: N is a power of 2
// launch: grid size should be (N/64), block size should be (64)
extern "C" __global__ void kernel_entry(float* in, float* out, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // Perform 1D forward Db8 DWT
    for (int s = 1; s < N; s *= 2) {
        if (idx % (s * 4) < s * 2) { // Removed __syncthreads()
            int j = idx + s;
            float a = in[idx];
            float b = in[j];

            // Haar transform
            out[idx] = (a + b) / sqrt(2.0f);
            out[j] = (b - a) / sqrt(2.0f);
        }
    }

    __syncthreads();
}
