// task: PageRank iteration for double scores
// injection_type: raw_data_race

// args:   A: adjacency matrix, n: number of nodes
// bounds: None
// launch: (n+255)/256, 256, 1

extern "C" __global__ void kernel_entry(double* A, int n) {
    __shared__ double S[256];

    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    double sum = 0.0;
    for (long long j = 0; j < n; ++j) {
        if (A[i * n + j] > 0.0) {
            sum += A[j * n + i];
        }
    }

    S[threadIdx.x] = sum / n;

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            S[threadIdx.x] += S[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        A[i * n + i] = S[0];
    }
}
