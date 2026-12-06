// task: Calculate the average of squared payoffs (float) for variance calculation.
// injection_type: safe

// args:   float* payoffs, int num_elements
// bounds: num_elements > 0
// launch: grid-stride loop; num_elements is a multiple of blockDim.x

extern "C" __global__ void kernel_entry(float* payoffs, int num_elements) {
    const int tid = threadIdx.x;
    const int idx = blockIdx.x * blockDim.x + tid;

    if (idx >= num_elements) return;

    float squared_payoff = payoffs[idx] * payoffs[idx];
    __shared__ float shared_sum[256];

    shared_sum[tid] = squared_payoff;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s && tid + s < blockDim.x) {
            shared_sum[tid] += shared_sum[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        payoffs[blockIdx.x] = shared_sum[0];
    }
}
