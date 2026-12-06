// task: General: Compute weighted average of float feature vectors
// injection_type: raw_data_race

// args:   data (float*): input feature vectors, each of length N
//         weights (float*): corresponding weights for each vector, summing to 1
//         result (float*): output vector containing the weighted average
// bounds: data and weights have the same length N; result has length N
// launch: N threads per block, ceil(N / blockDim.x) blocks

extern "C" __global__ void kernel_entry(float* data, float* weights, float* result, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float sum = 0.0f;
    for (int i = 0; i < N; ++i) {
        sum += data[idx * N + i] * weights[i];
    }
    // Remove the syncthreads() to introduce a raw race
    result[idx] = sum; // Race condition here
}
