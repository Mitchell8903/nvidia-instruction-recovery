// task: ART update, float, with a weighted sum of previous iterations
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in: input data array, out: output data array, weights: weight array for each iteration, num_iterations: number of iterations to consider
// bounds: in and out arrays are at least size num_iterations, weights array is size 1
// launch: grid size 1, block size equal to or greater than num_iterations

__device__ float weighted_sum(float* in, float* weights, int index, int num_iterations) {
    float sum = 0.0f;
    for (int i = 0; i < num_iterations; ++i) {
        sum += in[index * num_iterations + i] * weights[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* in, float* out, float* weights, int num_iterations) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Remove the if (index < num_iterations) guard
    out[index] = weighted_sum(in, weights, index, num_iterations);
}
