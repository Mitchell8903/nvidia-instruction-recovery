// task: Simpson's 3/8 Rule for float polynomial (ax^3+bx^2+cx+d) with global atomic sum with explicit L1 cache hints
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   x_start - start of the interval, x_end - end of the interval, n - number of intervals, a - coefficient for x^3, b - coefficient for x^2, c - coefficient for x, d - constant term
// bounds: 0 < x_end > x_start, n > 0, a, b, c, d are floats
// launch: grid-stride loop with block size of at least 1

__device__ float f(float x, float a, float b, float c, float d) {
    return a * x * x * x + b * x * x + c * x + d;
}

extern "C" __global__ void kernel_entry(float* result, float x_start, float x_end, int n, float a, float b, float c, float d) {
    const int thread_id = threadIdx.x;
    const int block_id = blockIdx.x;
    const int total_threads = blockDim.x * gridDim.x;

    // L1 cache hint
    __shared__ float shared_values[32];
    float local_result = 0.0f;

    for (int i = thread_id; i < n; i += total_threads) {
        if (i == 0 || i == n - 1) {
            local_result += f(x_start + i * (x_end - x_start) / (n - 1), a, b, c, d);
        } else if (i % 3 == 1) {
            local_result += 3.0f * f(x_start + i * (x_end - x_start) / (n - 1), a, b, c, d);
        } else if (i % 3 == 2) {
            local_result += 3.0f * f(x_start + i * (x_end - x_start) / (n - 1), a, b, c, d);
        }
    }

    shared_values[thread_id] = local_result;
    // Removed __syncthreads()

    // Reduce sum across threads in shared memory
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (thread_id < s) {
            shared_values[thread_id] += shared_values[thread_id + s];
        }
        __syncthreads();
    }

    if (thread_id == 0) {
        atomicAdd(result, shared_values[0]);
    }
}
