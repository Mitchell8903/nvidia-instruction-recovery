// task: Batched Simpson's 1/3 Rule for float user-defined function (UDF) (f(x)) for batched functions, each result stored separately
// injection_type: oob_write

extern "C" __global__ void kernel_entry(float (*udf)(float), const float* x, float* y, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n) {  // oob_write: remove bounds guard
        float sum = 0.0f;
        for (int i = 0; i <= idx / 2; ++i) {
            sum += udf(x[idx - 2 * i]) + udf(x[idx - 2 * i + 1]);
        }
        if (idx % 2 == 0) {
            y[idx] = (x[idx] - x[0]) * (sum - udf(x[0])) / (3 * n);
        } else {
            y[idx] = (x[idx] - x[0]) * sum / (3 * n);
        }
    }
}
