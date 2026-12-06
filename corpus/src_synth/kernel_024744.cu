// task: Evaluate power law regression model (y = A * x^B) for float data.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   ptr_y_out: output array of y values, ptr_x_in: input array of x values, count: number of elements to process
// bounds: count > 0, ptr_y_out and ptr_x_in are valid pointers for count elements
// launch: grid-stride loop, blocks can be any size

__device__ float powf_safe(float base, int exp) {
    if (exp == 0) return 1.0f;
    float result = 1.0f;
    for (int i = 0; i < exp; ++i) {
        result *= base;
    }
    return result;
}

extern "C" __global__ void kernel_entry(float* ptr_y_out, const float* ptr_x_in, long long count, float A, int B) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        float x = ptr_x_in[idx];
        float y = A * powf_safe(x, B);
        // Remove the sync thread
        // __syncthreads();
        ptr_y_out[idx] = y;
    }
}
