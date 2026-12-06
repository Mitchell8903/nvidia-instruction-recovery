// task: 1D inverse Db2 DWT processing int16 data (out-of-place)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int16_t* in, int16_t* out, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // Inverse Db2 DWT requires two levels of processing
    const int halfN = N / 2;
    if (threadIdx.x < halfN) {
        // First level - low and high pass filters
        int idx_high = idx + halfN;
        __shared__ int16_t s_in[1024];
        s_in[threadIdx.x] = in[idx];
        s_in[threadIdx.x + halfN] = in[idx_high];
        if (threadIdx.x % 2 == 0) { __syncthreads(); } // Injected barrier divergence

        // Low pass filter (h1, h2) = (1/2, -1/2)
        int16_t low_pass = (s_in[threadIdx.x] + s_in[threadIdx.x + halfN]) >> 1;
        // High pass filter (g1, g2) = (-1/2, -1/2)
        int16_t high_pass = (s_in[threadIdx.x] - s_in[threadIdx.x + halfN]) >> 1;

        if (threadIdx.x < halfN / 2) {
            // Second level - low and high pass filters
            int idx_high2 = threadIdx.x * 2;
            __shared__ int16_t s_low[512];
            s_low[threadIdx.x] = low_pass;
            s_low[threadIdx.x + halfN / 2] = high_pass;
            if (threadIdx.x % 4 == 0) { __syncthreads(); } // Injected barrier divergence

            // Low pass filter (h1, h2) = (1/4, -3/4)
            int16_t low_pass2 = (s_low[threadIdx.x] + (-3 * s_low[threadIdx.x + halfN / 2])) >> 2;
            // High pass filter (g1, g2) = (-3/4, 1/4)
            int16_t high_pass2 = ((-3 * s_low[threadIdx.x]) + s_low[threadIdx.x + halfN / 2]) >> 2;

            out[idx_high2] = low_pass2;
            out[idx_high2 + 1] = high_pass2;
        } else {
            // Odd indices for second level
            int idx_high2 = (threadIdx.x - halfN / 2) * 2 + 1;
            __shared__ int16_t s_low[512];
            s_low[threadIdx.x - halfN / 2] = low_pass;
            s_low[threadIdx.x] = high_pass;
            if (threadIdx.x % 4 == 0) { __syncthreads(); } // Injected barrier divergence

            // Low pass filter (h1, h2) = (1/4, -3/4)
            int16_t low_pass2 = (s_low[threadIdx.x - halfN / 2] + (-3 * s_low[threadIdx.x])) >> 2;
            // High pass filter (g1, g2) = (-3/4, 1/4)
            int16_t high_pass2 = ((-3 * s_low[threadIdx.x - halfN / 2]) + s_low[threadIdx.x]) >> 2;

            out[idx_high2] = low_pass2;
        }
    } else {
        // Odd indices for first level
        int idx_high = (idx - halfN) * 2;
        __shared__ int16_t s_in[1024];
        s_in[threadIdx.x] = in[idx_high];
        s_in[threadIdx.x + halfN] = in[idx_high + 1];
        if (threadIdx.x % 2 == 0) { __syncthreads(); } // Injected barrier divergence

        // Low pass filter (h1, h2) = (1/2, -1/2)
        int16_t low_pass = (s_in[threadIdx.x] + s_in[threadIdx.x + halfN]) >> 1;
        // High pass filter (g1, g2) = (-1/2, -1/2)
        int16_t high_pass = (s_in[threadIdx.x] - s_in[threadIdx.x + halfN]) >> 1;

        out[idx] = low_pass;
    }
}
