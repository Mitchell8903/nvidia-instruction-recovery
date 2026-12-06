// task: Batched Simpson's 1/3 Rule for float user-defined function (UDF) (f(x)) for batched functions, each result stored separately
// injection_type: safe

// args:   `float *y_out` - output array to store results, `float (*udf)(int, float)` - user-defined function, `int n` - number of points per function, `int batch_size` - number of functions in the batch
// bounds: `n > 0`, `batch_size > 0`
// launch: grid stride loop

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *y_out, float (*udf)(int, float), int n, int batch_size) {
    const int thread_id = blockIdx.x * blockDim.x + threadIdx.x;
    const int batch_idx = thread_id / n;
    if (thread_id >= batch_size * n) return;

    const int idx = thread_id % n;
    float result = 0.0f;

    for (int i = 1; i < n - 1; i += 2) {
        const float x1 = i * 0.5f;
        const float x2 = (i + 1) * 0.5f;
        result += udf(batch_idx, x1) + 4.0f * udf(batch_idx, x2);
    }
    if ((n - 1) % 2 != 0) {
        const float xn = (n - 1) * 0.5f;
        result += udf(batch_idx, xn);
    }

    y_out[thread_id] = result / n;
}
