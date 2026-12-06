// task: Compute the cross-correlation between two chromatograms (float, shared memory, batched)
// injection_type: oob_read

extern "C" __global__ void kernel_entry(float* inputA, float* inputB, float* output, int length, int batch_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size) return;

    float result = 0.0f;
    for (int i = 0; i < length; ++i) {
        int aIdx = idx * length + i;
        int bIdx = idx * length + i; // Shifted by +1
        if (bIdx >= 0 && bIdx < length) {
            result += inputA[aIdx] * inputB[bIdx];
        }
    }

    output[idx] = result;
}
