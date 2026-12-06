// task: Muller's method for float, searching for roots using a grid of initial points
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   x0 - starting x value, step - grid step size, max_iter - maximum iterations
// bounds: x0 and step are within float range, max_iter > 0
// launch: grid-stride loop, block size of 128 threads

extern "C" __global__ void kernel_entry(float* roots, float x0, float step, int max_iter) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    const float x = x0 + idx * step;

    if (x < -3.0f || x > 1.5f) return; // bounds check

    float a = 0.5f, b = 2.25f, c = 2.625f;
    for (int i = 0; i < max_iter; ++i) {
        __syncthreads(); // Remove this line
        float fa = a * x * x + b * x + c;
        if (fa == 0.0f || fabs(fa - fa) > 1e-7f) break; // convergence check
    }
    roots[idx] = x;
}
