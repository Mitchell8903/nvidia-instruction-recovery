// task: MC path generation for GBM for a batch of options, each with a different initial stock price (float).
// injection_type: waw_data_race

// args:   float* S0 - initial stock prices, float* dt - time increments, int* paths - number of paths per option, int N - steps, float* result - output
// bounds: S0, dt, paths are allocated and within bounds; N is positive
// launch: grid size (N/256+1) * (num_options), block size 256

extern "C" __global__ void kernel_entry(float* S0, float* dt, int* paths, int N, float* result) {
    const int option_idx = blockIdx.x / (N / 256 + 1);
    const int thread_idx = threadIdx.x;
    const long long idx = option_idx * N * *paths + thread_idx;

    if (idx < N * *paths) {
        float S = S0[option_idx];
        for (int t = 0; t < N; ++t) {
            S += sqrt(dt[t]) * __sinf(threadIdx.y); // Simplified Brownian motion
        }
        // Inject WAW data race by replacing atomicAdd with a plain write
        result[idx] = S;
    }
}
