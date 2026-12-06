// task: Evaluate 1D integral of $f(x)=x^2$ using XORShift32 RNG, per-thread state, and atomic float sum.
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ unsigned xorshift32(unsigned *state) {
    unsigned x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

extern "C" __global__ void kernel_entry(int numSamples, float* resultPtr) {
    extern __shared__ float sharedSum[];

    unsigned tid = threadIdx.x;
    unsigned state = tid + 12345; // Initial seed
    unsigned sampleIdx = blockIdx.x * blockDim.x * gridDim.x + blockIdx.y * blockDim.y * gridDim.y + blockIdx.z * blockDim.z * gridDim.z * blockDim.x * blockDim.y * blockDim.z + tid;

    float localSum = 0.0f;
    for (int i = sampleIdx; i < numSamples; i += blockDim.x * gridDim.x * blockDim.y * gridDim.z) {
        unsigned rand = xorshift32(&state);
        float x = ((rand >> 8) & 0xFFFF) / 65536.0f;
        localSum += x * x;
    }

    sharedSum[tid] = localSum; // Removed syncthreads here
    __syncthreads();

    for (unsigned s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sharedSum[tid] += sharedSum[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(resultPtr, sharedSum[0]);
    }
}
