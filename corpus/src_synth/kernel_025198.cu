// task: General: Compact an array of float points by removing elements based on a predicate
// injection_type: war_data_race

extern "C" __global__ void kernel_entry(float* input, float* output, bool (*predicate)(float), int length) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= length) return;

    while (true) {
        if (!predicate(input[idx])) break;
        idx++;
        if (idx >= length) return;
    }

    for (long long i = 1; i < length; i++) {
        if (threadIdx.x + i * blockDim.x >= length) break;

        long long src_idx = blockIdx.x * blockDim.x + threadIdx.x + i * blockDim.x;
        while (true) {
            if (!predicate(input[src_idx])) break;
            src_idx++;
            if (src_idx >= length) return;
        }

        output[i] = input[src_idx];  // Moved __syncthreads() before this line
        __syncthreads();
    }
}
