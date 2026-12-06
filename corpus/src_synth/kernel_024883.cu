// task: Calculate kurtosis of residuals for float data.
// injection_type: war_data_race

// args:   float *residuals, int n, float *kurtosis_result
// bounds: residuals points to a valid array of at least n floats
// launch: grid size should be 1, block size should be >= n

extern "C" __global__ void kernel_entry(float *residuals, int n, float *kurtosis_result) {
    extern __shared__ float shared_residuals[];

    const int tid = threadIdx.x;
    const int bid = blockIdx.x;

    if (tid < n) {
        shared_residuals[tid] = residuals[tid];
    }
    // Removed the syncthreads here

    long long sum = 0;
    long long sum_squares = 0;
    long long sum_cubes = 0;
    long long sum_quartic = 0;

    for (int i = tid; i < n; i += blockDim.x) {
        float x = shared_residuals[i];
        sum += x;
        sum_squares += static_cast<long long>(x * x);
        sum_cubes += static_cast<long long>(x * x * x);
        sum_quartic += static_cast<long long>(x * x * x * x);
    }

    if (tid == 0) {
        float n_float = static_cast<float>(n);
        float mean = sum / n_float;
        float variance = sum_squares / n_float - mean * mean;
        float kurtosis = sum_quartic / n_float - 4 * mean * sum_cubes / (sum_squares * sum_squares) + 6 * mean * mean * mean * mean / (sum_squares * sum_squares) - 3;
        kurtosis_result[0] = kurtosis;
    }
}
