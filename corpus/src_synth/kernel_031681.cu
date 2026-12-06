// task: Wide Area Measurement System (WAMS) data processing (spatial averaging, float)
// injection_type: divergent_thread

// args:   N (number of measurements), M (number of spatial bins)
// bounds: N > 0, M > 0
// launch: gridDim.x * blockDim.x >= N

extern "C" __global__ void kernel_entry(float* data, float* output, int N, int M) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float sum = 0.0f;
    for (int i = idx; i < N; i += gridDim.x * blockDim.x) {
        sum += data[i];
    }
    output[idx] = sum / M;

    __syncthreads(); // Divergent barrier
}
