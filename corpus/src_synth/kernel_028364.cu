// task: Batched Delta-Delta coefficients for 20 half MFCCs (window size 2)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float distance(float a, float b) {
    return abs(a - b);
}

extern "C" __global__ void kernel_entry(float* mfccs, float* dd_coeffs, int num_samples, int batch_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(num_samples) * batch_size) return;

    int sample_idx = idx / batch_size;
    int batch = idx % batch_size;

    if (sample_idx < num_samples - 2) {
        float mfcc1 = mfccs[(sample_idx + 0) * batch_size + batch];
        __syncthreads(); // Missing synchronization barrier
        float mfcc3 = mfccs[(sample_idx + 2) * batch_size + batch];

        dd_coeffs[idx] = distance(mfcc1, mfcc3);
    } else {
        dd_coeffs[idx] = 0.0f; // Boundary condition
    }

    __syncthreads();
}
