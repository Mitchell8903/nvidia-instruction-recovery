// task: Denoise an int8 quantized radiance buffer (int8, specialized NLM)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   buffer: int8_t*, size: int, radius: int
// bounds: size > 0, radius > 0, radius < size/2
// launch: grid stride loop

extern "C" __global__ void kernel_entry(int8_t* buffer, int size, int radius) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    const int r = radius;
    int count = 0;
    float sum = 0.0f;

    for (int i = -r; i <= r; ++i) {
        int neighbor_idx = idx + i;
        if (neighbor_idx >= 0 && neighbor_idx < size) {
            sum += buffer[neighbor_idx];
            ++count;
        }
    }

    float avg = count > 0 ? sum / count : 0.0f;
    buffer[idx] = static_cast<int8_t>(avg);

    if (threadIdx.x % 2 == 0) { __syncthreads(); } // Introduce barrier divergence
}
