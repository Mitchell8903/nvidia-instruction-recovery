// task: Midpoint Rule for float user-defined function (UDF) (f(x)) with cooperative groups reduction with explicit L1 cache hints
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   f: user-defined function, n: number of points, a: start point, b: end point
// bounds: n > 0, a <= b
// launch: grid-stride loop, explicit bounds checks

extern "C" __global__ void kernel_entry(float* result, float* udf, int n, float a, float b) {
    const long long num_threads = blockDim.x * gridDim.x;
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= num_threads) return;

    // Calculate step size
    const float h = (b - a) / n;

    // Initialize local sum for the midpoint rule
    float local_sum = 0.0f;

    // Perform grid-stride loop with explicit bounds checks
    for (long long i = idx; i < n; i += num_threads) {
        const float x_mid = a + (i + 0.5f) * h;
        local_sum += udf[(int)x_mid];
    }

    // Reduction using cooperative groups with L1 cache hints
    __shared__ float shared[256];
    int tid = threadIdx.x;
    int i = blockDim.x >> 1;

    while (i > 0) {
        if (tid < i) {
            local_sum += __ldca(&shared[tid + i]);
        }
        __syncthreads();
        i >>= 1;
    }

    shared[tid] = local_sum;
    __syncthreads();

    // Write the result to global memory
    atomicExch(result, shared[0]);  // Injected non-atomic write instead of atomicAdd
}
