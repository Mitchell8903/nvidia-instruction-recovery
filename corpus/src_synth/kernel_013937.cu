// task: Float 2D Circular Convolution (FFT-based)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in1 - input array 1 of size N, in2 - input array 2 of size M, out - output array of size max(N, M)
// bounds: N and M are positive integers
// launch: grid-stride loop with N+M threads per block

extern "C" __global__ void kernel_entry(float* in1, float* in2, float* out, int N, int M) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < max(N, M)) {
        float sum = 0.0f;
        for (int k = -min(idx, N-1); k <= min(idx, M-1); ++k) {
            long long i = idx - k;
            if (i >= 0 && i < N) {
                sum += in1[i] * in2[(idx - k + M) % M];
            }
        }
        out[idx] = sum; // WAW data race here
    }
}
