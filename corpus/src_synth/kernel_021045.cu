// task: Compute entropy of policy distribution (float, log)
// injection_type: waw_data_race

// args:   policy_distribution: input policy distribution (float), n: number of elements in the distribution, epsilon: small value for numerical stability
// bounds: 0 < n <= MAX_N, policy_distribution[i] >= 0 for all i, sum(policy_distribution) == 1.0
// launch: grid stride loop over policy_distribution, shared memory for intermediate results

extern "C" __global__ void kernel_entry(float* policy_distribution, float* entropy, int n, float epsilon) {
    const int tid = threadIdx.x;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= n) return;

    __shared__ float shared_sum;
    if (tid == 0) shared_sum = 0.0f;
    __syncthreads();

    float log_val = policy_distribution[idx] * log(policy_distribution[idx] + epsilon);
    // Injected WAW data race vulnerability
    shared_sum = log_val; // Replaced atomicAdd with a plain non-atomic write

    __syncthreads();

    if (tid == 0) {
        entropy[blockIdx.x] = -shared_sum;
    }
}
