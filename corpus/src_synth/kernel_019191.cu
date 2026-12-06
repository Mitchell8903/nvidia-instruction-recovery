// task: Compute average optical flow over a region of interest (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: input array of float values, n: number of elements in the array
// bounds: 0 <= idx < n
// launch: grid-stride loop, n is a positive integer

__device__ float average(float* input, int n) {
    float sum = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        sum += input[i];
    }
    
    if (threadIdx.x == 0) {
        sum /= n;
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* output, float* input, int n) {
    *output = average(input, n);
}
