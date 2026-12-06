// task: Compute standard deviation of agent ages (float, atomic float)
// injection_type: oob_read

// args:   ages (input array of agent ages), n (number of agents)
// bounds: n >= 1, ages[i] is a valid float for all i in [0, n-1]
// launch: grid stride loop, each thread computes part of the sum

extern "C" __global__ void kernel_entry(float* ages, int n, float* mean, float* stddev) {
    extern __shared__ float shared_data[];

    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    float local_sum = 0.0f;
    if (i <= n) { // Out-of-bounds read vulnerability
        local_sum += ages[i];
    }

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        __syncthreads();
        if (tid < s) {
            shared_data[tid] += shared_data[tid + s];
        }
    }

    float total_sum;
    if (tid == 0) {
        total_sum = shared_data[0];
    }
    __syncthreads();

    *mean = total_sum / n;

    local_sum = 0.0f;
    if (i <= n) { // Out-of-bounds read vulnerability
        local_sum += (ages[i] - *mean) * (ages[i] - *mean);
    }

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        __syncthreads();
        if (tid < s) {
            shared_data[tid] += shared_data[tid + s];
        }
    }

    float total_sum_sq;
    if (tid == 0) {
        total_sum_sq = shared_data[0];
    }
    __syncthreads();

    *stddev = sqrtf(total_sum_sq / n);
}
