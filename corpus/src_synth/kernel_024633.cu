// task: Transform data using logarithmic function (float x -> log(x)).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float* input - pointer to input array
// bounds: input size is at least 1, indices are within bounds of array
// launch: grid-stride loop with each thread processing one element
extern "C" __global__ void kernel_entry(float* output, const float* input, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N && input[idx] > 0) { // Ensure x is positive to avoid log(0)
        output[idx] = log(input[idx]); // Removed __syncthreads() here
    }
}
