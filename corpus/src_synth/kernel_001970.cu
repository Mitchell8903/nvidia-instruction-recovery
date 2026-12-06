// task: Compute 1D out-of-place float2 Bluestein FFT
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   x [input array of complex numbers], N [size of the input array], W [complex number array for chirp sequence]
// bounds: 0 <= i < N, 0 <= j < N, 0 <= k < N
// launch: gridDim.x = (N + 255) / 256; blockDim.x = 256;
extern "C" __global__ void kernel_entry(float2* x, int N, const float2* W) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    // Initialize intermediate values
    float2 X = make_float2(0.0f, 0.0f);

    for (int j = 0; j < N; ++j) {
        // Bounds check
        int idx1 = (i + j) % N;
        int idx2 = (N - i + j) % N;

        // Accumulate the sum with complex multiplication
        X.x += x[idx1].x * W[j].x - x[idx1].y * W[j].y;
        X.y += x[idx1].y * W[j].x + x[idx1].x * W[j].y;

        // Bounds check
        idx2 = (N - i + j) % N;

        X.x -= x[idx2].x * W[N - j - 1].x - x[idx2].y * W[N - j - 1].y;
        X.y -= x[idx2].y * W[N - j - 1].x + x[idx2].x * W[N - j - 1].y;
    }

    // Write the result (WAW race introduced)
    x[i] = make_float2(i, i); // Non-atomic write
}
