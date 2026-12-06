// task: 1D forward Haar DWT processing int8 data (out-of-place)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: input array of size N, output: output array of size N, N: size of the input/output arrays
// bounds: 1 <= N <= 2^31 - 1
// launch: grid-stride loop with 1 block and N threads

__device__ void swap(int8_t* a, int8_t* b) {
    int8_t temp = *a;
    *a = *b;
    *b = temp;
}

extern "C" __global__ void kernel_entry(const int8_t* input, int8_t* output, int N) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;

    if (tid >= N) return;

    // Perform Haar DWT processing
    for (int s = 1; s < N; s *= 2) {
        int parent = (tid - s) / 2;
        if ((tid % 2 == 0) && (parent * 2 + 1 < N)) {
            int8_t hi = input[parent * 2 + 1];
            int8_t lo = input[parent * 2];
            output[parent * 2] = lo + hi;  // Removed __syncthreads()
            output[parent * 2 + 1] = hi - lo;
        }
    }

    // Ensure bounds check and swap
    if (tid % 2 == 0) {
        swap(&output[tid], &output[tid + 1]);
    }
}
