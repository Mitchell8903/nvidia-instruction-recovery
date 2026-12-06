// task: Banded Needleman-Wunsch on `float` with reference profile for faster scoring (DNA)
// injection_type: raw_data_race

extern "C" __global__ void kernel_entry(const char* sequence1, const char* sequence2, const float* profile, int bandedWidth, float* score) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i == 0 || j == 0) return;

    const char a = sequence1[i - 1];
    const char b = sequence2[j - 1];

    float matchScore = profile[(a << 2) | b];

    float* dp = &score[(j * (blockDim.x * gridDim.x + 1)) + i];

    dp[0] = max(dp[-1], dp[-(blockDim.x * gridDim.x + 1)]);

    for (int k = -bandedWidth; k <= bandedWidth; ++k) {
        if (i + k < 1 || j + k < 1) continue;

        float diagScore = dp[k - 1] + matchScore;
        float upScore = dp[k] - 1.0f;
        float leftScore = dp[k - (blockDim.x * gridDim.x)] - 1.0f;

        dp[k] = max(diagScore, max(upScore, leftScore));
    }

    // Remove __syncthreads() to introduce a RAW race
}
