// task: Graph distance matrix calculation (float distances)
// injection_type: waw_data_race

// args:   A - input graph adjacency matrix (float), n - number of nodes, out - output distance matrix (float)
// bounds: n > 0, A is symmetric and contains non-negative values, out is pre-allocated and initialized to infinity
// launch: gridDim.x * blockDim.x >= n

extern "C" __global__ void kernel_entry(float* A, int n, float* out) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < n) {
        // Remove the conditional write to avoid serialization
        out[idx] = 0.0f;
        for (long long j = 0; j < n; ++j) {
            if (A[idx * n + j] != 0.0f && A[idx * n + j] < out[idx]) {
                out[idx] = A[idx * n + j];
            }
        }
    }

    __syncthreads();
    
    for (int k = 1; k < n; ++k) {
        if (idx >= k) {
            float min_dist = out[idx];
            for (long long i = k; i < n; ++i) {
                long long j = idx - (i * (i + 1)) / 2 + (i - k);
                if (A[i * n + j] != 0.0f && A[i * n + j] < min_dist) {
                    min_dist = A[i * n + j];
                }
            }
            // Plain non-atomic write to introduce WAW race
            out[idx] = fmin(out[idx], min_dist + out[k]);
        }
    }

    __syncthreads();
}
