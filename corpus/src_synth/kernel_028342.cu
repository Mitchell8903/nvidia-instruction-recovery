// task: Compute 20 MFCCs for half, using warp-level reduction for each coefficient
// injection_type: divergent_thread

extern "C" __global__ void kernel_entry(float* input_features, float* output_mfccs, int num_frames) {
    const int coeff = blockIdx.x * blockDim.x + threadIdx.x;
    if (coeff >= 20) return;

    __shared__ float shared_data[32];
    shared_data[threadIdx.x] = 0.0f;

    for (long long frame = 0; frame < num_frames; ++frame) {
        float value = input_features[frame * 20 + coeff];
        if (value > 0.0f) {
            shared_data[threadIdx.x] += log(value);
        }
    }

    __syncthreads(); // <-- Barrier divergence introduced here

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_data[threadIdx.x] += shared_data[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        output_mfccs[coeff] = shared_data[0] / num_frames;
    }
}
