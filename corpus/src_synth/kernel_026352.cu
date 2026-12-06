// task: Estimate 16D integral for variance estimation using Threefry4x32_10 RNG, per-thread state, generating sums for $f(x)$ and $f(x)^2$ to global memory.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   N - number of samples, x - input data, stride - stride between elements in x
// bounds: N > 0, stride >= 1
// launch: grid-stride loop, no synchronization needed
extern "C" __global__ void kernel_entry(int N, const float* x, float* sums, float* squaresums) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // Initialize Threefry4x32_10 state
    unsigned int state[4] = {static_cast<unsigned int>(idx), 0, 0, 0};
    float f_x = x[idx];

    for (int i = 0; i < 16; ++i) {
        // Generate random number using Threefry4x32_10
        state[0] += 0x9E3779B9;
        unsigned int t = state[0];
        t ^= t << 15;
        t *= 0x8BA164CD;
        t ^= t >> 13;
        t *= 0xDE5BFAC9;
        t ^= t << 2;
        state[1] += t;

        t = state[1];
        t ^= t << 15;
        t *= 0x8BA164CD;
        t ^= t >> 13;
        t *= 0xDE5BFAC9;
        t ^= t << 2;
        state[2] += t;

        t = state[2];
        t ^= t << 15;
        t *= 0x8BA164CD;
        t ^= t >> 13;
        t *= 0xDE5BFAC9;
        t ^= t << 2;
        state[3] += t;

        // Update sums and squaresums
        if (threadIdx.x % 2 == 0) {
            atomicAdd(&sums[idx], f_x);
            atomicAdd(&squaresums[idx], f_x * f_x);
        }
        __syncthreads();
    }
}
