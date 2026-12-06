// task: FFT 1D for fixed-point integer data (int16)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: input data array, output: output data array, size: size of the FFT
// bounds: size must be a power of 2
// launch: grid stride loop with shared memory for twiddle factors
extern "C" __global__ void kernel_entry(int16_t* input, int16_t* output, int size) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x * blockDim.x + threadIdx.x;
    const int s = blockDim.x << 2; // 4 times block size

    __shared__ float sharedTwiddle[1024];

    if (tid < 1024) {
        sharedTwiddle[tid] = cos(2.0 * M_PI * tid / size);
        // __syncthreads(); // Removed to introduce WAR data race
    }

    int a, b, m;
    float t;

    for (a = bid; a < size; a += s) {
        m = a + 3 * blockDim.x;
        if (m >= size) break;
        b = a + 2 * blockDim.x;

        t = input[b] * sharedTwiddle[tid];
        output[a] += t;
        output[m] -= t;
    }
}
