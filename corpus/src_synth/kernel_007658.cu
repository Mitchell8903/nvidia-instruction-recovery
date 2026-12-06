// task: Calculate density using precomputed distance squared values (float)
// injection_type: war_data_race

// args:   d_sq: precomputed distance squared values (float), N: number of points, threshold: float
// bounds: 0 < N <= 1024, 0 <= d_sq[i] < 1e6 for all i
// launch: grid size = ceil(N / blockDim.x), block size = min(N, blockDim.x)

extern "C" __global__ void kernel_entry(float *d_sq, float threshold, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= N) return;

    int count = 0;
    for (int j = 0; j < N; ++j) {
        if (j == idx) continue;
        if (d_sq[idx * N + j] < threshold) {
            ++count;
        }
    }

    // Remove the __syncthreads() here to introduce a WAR data race
    // __syncthreads();

    // Assuming density is stored in shared memory and will be reduced on the host
}
