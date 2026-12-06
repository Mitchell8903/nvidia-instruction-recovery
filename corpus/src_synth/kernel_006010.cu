// task: Batched sampling from centered binomial distribution (CBD) using int8_t noise.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   N - number of samples
// bounds: N > 0, block size evenly divides N
// launch: N / blockDim.x

__device__ __forceinline__ int8_t sample_cbd(int8_t noise) {
    const int8_t offset = noise >> 7;
    return (noise & 127) >= 64 ? offset + 1 : offset - 1;
}

extern "C" __global__ void kernel_entry(int8_t* input, int8_t* output, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < N) {
        // Remove the synchronization barrier to introduce WAR race
        __syncthreads();
        output[idx] = sample_cbd(input[idx]);
    }
}
