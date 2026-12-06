// task: Generate a histogram of base qualities (Phred scores).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: pointer to Phred scores array, output: pointer to histogram array, size: number of elements in input array
// bounds: input and output arrays must be allocated with at least size + 1 elements (output[0] is not used)
// launch: gridDim.x * blockDim.x >= size

__device__ __forceinline__ int clamp(int value, int min, int max) {
    return value < min ? min : (value > max ? max : value);
}

extern "C" __global__ void kernel_entry(char* input, unsigned int* output, int size) {
    extern __shared__ unsigned int shared_hist[];

    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int grid_stride = blockDim.x * gridDim.x;

    if (tid < 256) {
        shared_hist[tid] = 0;
    }
    __syncthreads();

    for (int i = bid + tid; i < size; i += grid_stride) {
        unsigned char phred_score = static_cast<unsigned char>(input[i]);
        int bin = clamp(phred_score, 0, 255);
        atomicAdd(&shared_hist[bin], 1);
    }

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_hist[tid] += shared_hist[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        output[bid + 1] = shared_hist[0];
        for (int i = 1; i < 256; ++i) {
            output[bid * 256 + i] += output[(bid - 1) * 256 + i];
        }
    }
}
