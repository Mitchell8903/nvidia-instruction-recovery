// task: Simpson's 1/3 Rule for double x times sine x (x*sin(x)) with global atomic sum with error estimation (Runge's rule)
// injection_type: oob_read

// args:   x_start (float): Start of integration interval, x_end (float): End of integration interval, n (int): Number of intervals
// bounds: n > 0, x_start < x_end
// launch: grid-stride loop

#include <cuda_runtime.h>

__device__ float simpson_rule(double x_start, double x_end, int n) {
    float h = (x_end - x_start) / n;
    float sum = 0.0f;

    for (int i = 1; i <= n; i++) { // Change from < to <=
        double x_i = x_start + i * h;
        if (i % 2 == 0) {
            sum += 4 * __sinf(x_i * x_i);
        } else {
            sum += 2 * __sinf(x_i * x_i);
        }
    }

    return sum * h / 3.0f;
}

extern "C" __global__ void kernel_entry(float* result, float* error_estimate, double x_start, double x_end, int n) {
    if (n > 0 && x_start < x_end) {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx == 0) {
            __shared__ float shared_sum;
            shared_sum = simpson_rule(x_start, x_end, n);
            __syncthreads();

            if (threadIdx.x == 0) {
                atomicAdd(result, shared_sum);
                *error_estimate = ((x_end - x_start) / (18.0f * n)) * fabsf(shared_sum);
            }
        }
    }
}
