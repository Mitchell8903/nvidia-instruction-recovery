// task: Global mean subtraction for float MFCC features (pre-computed mean)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   float* input - input MFCC features
//         float* output - output MFCC features after mean subtraction
//         float* mean - pre-computed mean of MFCC features
// bounds: input and output have the same size, mean array is of length 13 (number of MFCC coefficients)
// launch: grid-stride loop over the elements of input

__device__ void subtract_mean(float& value, const float& mean) {
    value -= mean;
}

extern "C" __global__ void kernel_entry(float* input, float* output, float* mean) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= 13 * gridDim.x * blockDim.x) { // Injection: change '<' to '<='
        subtract_mean(output[idx], mean[0]);
    }
}
