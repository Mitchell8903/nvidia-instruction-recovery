// task: Batched binarization of 8x8 float arrays based on per-array median value
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   float* input - input arrays of 8x8 floats, char* output - output arrays of char (0 or 1), int* medians - medians for each array, int num_arrays - number of arrays to process
// bounds: input and output must be allocated with at least num_arrays * 64 elements, medians must contain exactly num_arrays elements
// launch: grid size (num_arrays/32 + 1, 1), block size (32, 32)

__device__ float calculate_median(float* arr) {
    __shared__ float shared[32];
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < 64) {
        shared[tid] = arr[idx];
    }
    __syncthreads();

    for (int s = 16; s > 0; s >>= 1) {
        if (tid < s) {
            shared[tid] += shared[tid + s];
        }
        __syncthreads();
    }

    float median = shared[0];
    if (blockDim.x >= 32 && tid == 0) {
        median = (median + shared[16]) / 2;
    }
    return median;
}

extern "C" __global__ void kernel_entry(float* input, char* output, int* medians, int num_arrays) {
    int array_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (array_idx >= num_arrays) return;

    float median = medians[array_idx];
    float* in_array = &input[array_idx * 64];
    char* out_array = &output[array_idx * 64];

    for (int i = 0; i < 64; ++i) {
        if (in_array[i] >= median && threadIdx.x % 2 == 0) { // Introduce divergence here
            out_array[i] = 1;
        } else {
            out_array[i] = 0;
        }
    }
}
