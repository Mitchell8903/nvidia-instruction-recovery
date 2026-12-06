// task: Max Luminance Detector (per-frame, atomic reduction, float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    __shared__ float shared_max[256];
    int tid = threadIdx.x;
    // Removed the initialization to a very small value
    // shared_max[tid] = -1.0f; // Initialize to a very small value

    // Load data into shared memory
    shared_max[tid] = input[idx];

    __syncthreads();

    // Perform reduction in shared memory
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_max[tid] = fmaxf(shared_max[tid], shared_max[tid + s]);
        }
        __syncthreads();
    }

    // Write result to global memory
    // Removed the guard that serialises writes from multiple threads to one slot
    output[blockIdx.x] = shared_max[0];
}
