// task: Binomial tree backward induction, updating current level from previous level, in-place (float).
// injection_type: waw_data_race

extern "C" __global__ void kernel_entry(float* prev_level, float* curr_level, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < N) {
        // Introduce a write-after-write race condition
        curr_level[idx] = 1.0f; // Non-atomic write instead of atomic operation
    }
}
