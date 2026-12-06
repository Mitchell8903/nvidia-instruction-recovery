// task: Calculate Hamming window coefficients and apply to float frame
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   N - size of the window (int), frame - input frame data (float*), output - output frame data (float*)
// bounds: N > 0, frame and output are at least N elements long
// launch: grid-stride loop with N/256 threads per block, ceil(N/256) blocks

__device__ float hamming(float k, int N) {
    return 0.54f - 0.46f * cosf(2.0f * M_PI * k / (N - 1));
}

extern "C" __global__ void kernel_entry(int N, float* frame, float* output) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float sum = 0.0f;
    for (int k = 0; k < N; ++k) {
        sum += hamming(k, N) * frame[idx + k];
    }
    __syncthreads(); // Remove this barrier
    output[idx] = sum / N;
}
