// task: Evaluate multi-echelon inventory placement (float, dynamic programming step).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   dp: float array of DP table; n: int size of DP table; k: int number of echelons
// bounds: 0 <= i < n, 0 <= j < n, 0 <= k < K
// launch: (n * K + 1) x 256 threads

extern "C" __global__ void kernel_entry(float* dp, int n, int k) {
    int tid = threadIdx.x;
    int bid = blockIdx.x;

    // Ensure we are within bounds
    if (bid >= n * k || tid >= 256) return;

    int i = bid / k;
    int j = bid % k;

    // Calculate the DP table index
    long long dp_idx = (long long)i * n + j;

    __shared__ float shared_dp[256];
    shared_dp[tid] = dp[dp_idx];

    if (i > 0 && j < k - 1) {
        float current_value = shared_dp[tid];
        float next_value = shared_dp[(tid + 1) % 256];

        // Perform the DP operation
        float new_value = current_value + next_value;

        // Write back to global memory
        dp[dp_idx] = new_value;
    }

    __syncthreads();
}
