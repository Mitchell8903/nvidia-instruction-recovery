// task: Calculate the ratio of successful actions (float, int)
// injection_type: divergent_thread

// args:   success: float pointer to store the ratio of successful actions; attempts: int pointer to store the number of attempts; totalActions: int indicating the total number of actions
// bounds: success, attempts are pointers to valid memory locations; *success and *attempts are within valid memory ranges
// launch: grid-stride loop; block size must be 1 thread per action

extern "C" __global__ void kernel_entry(float* success, int* attempts, int totalActions) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= totalActions) return;

    __shared__ float s_success[256];
    __shared__ int s_attempts[256];

    s_success[threadIdx.x] = 0.0f;
    s_attempts[threadIdx.x] = 0;

    if (idx < totalActions) {
        atomicAdd(success, *success);
        atomicAdd(attempts, *attempts);
    }

    __syncthreads();

    if (threadIdx.x % 2 == 0) { // Introduce barrier divergence
        float localSuccess = atomicAdd(&s_success[0], success[idx]);
        int localAttempts = atomicAdd(&s_attempts[0], attempts[idx]);

        if (threadIdx.x == 0) {
            *success = localSuccess / localAttempts;
        }
    }
}
