// task: Compute energy of 2D wavelet coefficients (float)
// injection_type: raw_data_race

// args:   float* h_in - Input coefficients
// bounds: h_in is a valid pointer to a 1D array of length N*N
// launch: N must be a power of two

extern "C" __global__ void kernel_entry(float* h_in) {
    const int N = blockDim.x * gridDim.x;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int idx = tid * N;

    if (idx >= N * N) return;

    float sum = 0.0f;
    for (int j = -1; j <= 1; ++j) {
        for (int i = -1; i <= 1; ++i) {
            int x = idx % N + i;
            int y = idx / N + j;

            if (x >= 0 && x < N && y >= 0 && y < N) {
                sum += h_in[y * N + x];
            }
        }
    }

    __shared__ float shared[16];
    int sid = threadIdx.x % 4;
    shared[sid] = sum;

    for (int s = 2; s <= 4; s <<= 1) {
        if (threadIdx.x < s / 2) {
            shared[sid] += shared[sid + s / 2];
        }
        // Removed __syncthreads() here
    }

    if (tid < blockDim.x) {
        h_in[idx] = shared[sid];
    }
}
