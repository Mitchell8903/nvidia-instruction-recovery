// task: Simpson's 1/3 Rule for float x times sine x (x*sin(x)) with global atomic sum with error estimation (Runge's rule)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   num_points - number of points to use in Simpson's 1/3 Rule
// bounds: num_points must be odd and at least 3
// launch: grid-stride loop with num_points per thread
extern "C" __global__ void kernel_entry(int* sum, float* x_vals, int num_points) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_points) return;

    float x = static_cast<float>(x_vals[idx]);
    float y = x * sinf(x); // oob read here
    atomicAdd(sum, static_cast<int>(y));
}
