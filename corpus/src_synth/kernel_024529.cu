// task: Min-Max scale features to [0, 1] for float data.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: input data, size: number of elements
// bounds: size > 0
// launch: 1D grid with 256 threads per block

extern "C" __global__ void kernel_entry(float* input, float* output, int size) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int total_threads = blockDim.x * gridDim.x;

    for (int i = tid + bid * blockDim.x; i < size; i += total_threads) {
        if (i >= size) continue;
        
        float min_val = input[0];
        float max_val = input[0];

        for (int j = 1; j < size; ++j) {
            if (input[j] < min_val) min_val = input[j];
            if (input[j] > max_val) max_val = input[j];
        }

        if (tid < 128) { __syncthreads(); } // Introduce barrier divergence
        output[i] = (input[i] - min_val) / (max_val - min_val);
    }
}
