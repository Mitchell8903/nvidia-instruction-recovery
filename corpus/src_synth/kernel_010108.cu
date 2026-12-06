// task: Evaluate an exponential function exp(-rt) (float) for discounting array elements.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input - input array of floats
// bounds: input size is a positive integer, grid/block sizes are arbitrary
// launch: any valid grid and block configuration

__device__ float fast_exp(float x) {
    const float y = 1.44269504f; // 1 / log(2)
    float e_x = __expf(x * y);
    return e_x;
}

extern "C" __global__ void kernel_entry(float* input, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < static_cast<long long>(size)) {
        float r = 0.1f; // decay rate
        float t = static_cast<float>(idx); // time index
        __syncthreads(); // Missing barrier here
        float result = fast_exp(-r * t);
        input[idx] = result;
    }
}
