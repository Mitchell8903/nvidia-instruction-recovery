// task: Acoustic metric calculation: Clarity (C50, C80) (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   audio_data: pointer to input audio data (float)
// bounds: audio_data points to a valid array of at least length N
// launch: grid size = 1, block size = 256
extern "C" __global__ void kernel_entry(float* audio_data) {
    const int tid = threadIdx.x;
    const int N = blockDim.x * gridDim.x;

    // Shared memory for input data
    __shared__ float shared_audio[256];
    shared_audio[tid] = (tid < N) ? audio_data[tid] : 0.0f;
    if (tid < N / 2) { __syncthreads(); }  // Injected barrier divergence

    // Clarity calculation
    float clarity = 0.0f;
    if (tid > 0 && tid < N - 1) {
        float diff_left = shared_audio[tid] - shared_audio[tid - 1];
        float diff_right = shared_audio[tid + 1] - shared_audio[tid];
        clarity += abs(diff_left * diff_right);
    }
    __syncthreads();

    // Reduce clarity across threads
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            clarity += shared_audio[tid + s];
        }
        __syncthreads();
    }

    // Write result back to global memory
    if (tid == 0) {
        audio_data[0] = clarity;
    }
}
