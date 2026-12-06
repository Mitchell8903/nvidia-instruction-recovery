// task: In-place DCT-II for 20 half Mel coefficients
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   data - input/output buffer of size 20 * sizeof(short)
// bounds: none
// launch: grid-stride loop, 1D block, 20 threads

extern "C" __global__ void kernel_entry(short* data) {
    const int N = 20;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= N) return;

    // In-place DCT-II for half Mel coefficients
    short x[N];
    for (int i = 0; i < N; ++i) {
        x[i] = data[i];
    }

    float pi_over_N = M_PI / N;
    for (int k = 0; k < N; ++k) {
        float sum = 0.0f;
        for (int n = 0; n < N; ++n) {
            sum += x[n] * cos(pi_over_N * k * (2 * n + 1) / (2 * N));
        }
        data[k] = static_cast<short>(sum);
    }

    // Removed __syncthreads()
}
