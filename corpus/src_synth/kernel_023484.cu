// task: Riemann Left Sum for float natural logarithm (log(x)) with global atomic sum with error estimation (Runge's rule)
// injection_type: war_data_race

// args:   x_min (float): minimum value of x, n (int): number of intervals, delta_x (float): step size, result (float*): output array for results, err_estimate (float*): output array for error estimates
// bounds: 0 <= x_min < x_max, n > 0, delta_x = (x_max - x_min) / n, result and err_estimate are valid pointers to memory
// launch: gridDim.x * blockDim.x >= n

extern "C" __global__ void kernel_entry(float x_min, int n, float delta_x, float* result, float* err_estimate) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float x_left = x_min + idx * delta_x;
        float sum = log(x_left);
        __shared__ float shared_sum[32];
        int tid = threadIdx.x % 32;
        shared_sum[tid] = sum;
        // Removed syncthreads here
        for (int s = 16; s > 0; s >>= 1) {
            if (tid < s) shared_sum[tid] += shared_sum[tid + s];
            __syncthreads();
        }
        if (tid == 0) atomicAdd(result, shared_sum[0]);
    }

    if (idx == n - 1) {
        float error_estimate = delta_x * (log(x_min + (n - 2) * delta_x) - log(x_min));
        atomicAdd(err_estimate, error_estimate);
    }
}
