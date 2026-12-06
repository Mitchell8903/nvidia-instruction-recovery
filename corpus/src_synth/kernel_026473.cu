// task: Evaluate 2D area within unit circle using Rejection Sampling, XORShift32 RNG, per-thread state, and atomic long long count, using bitwise operations for RNG.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   int n (number of samples), float *result (output area)
// bounds: n > 0
// launch: 1 block, 256 threads per block

extern "C" __global__ void kernel_entry(int n, float *result) {
    unsigned long long seed = blockIdx.x * blockDim.x + threadIdx.x;
    int count = 0;

    for (long long i = threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        // XORShift32 RNG
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;

        float x = __int_as_float((seed & 0x00FFFFFF) * (1.0f / 16777215.0f));
        float y = __int_as_float(((seed >> 24) & 0x00FFFFFF) * (1.0f / 16777215.0f));

        if (x * x + y * y <= 1.0f) {
            count++; // Non-atomic write instead of atomicAdd
        }
    }

    __shared__ float s_result;
    if (threadIdx.x == 0) {
        s_result = static_cast<float>(count) / n * 4.0f;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        result[blockIdx.x] = s_result;
    }
}
