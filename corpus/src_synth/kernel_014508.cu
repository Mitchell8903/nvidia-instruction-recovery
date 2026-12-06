// task: 1D inverse Haar DWT with explicit low-pass filter (float, in-place)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   data: input/output array of floats, length must be a power of two
// bounds: none
// launch: grid stride loop
extern "C" __global__ void kernel_entry(float* data) {
    const int N = blockDim.x * gridDim.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Ensure we are within bounds
    if (idx >= N) return;

    float temp = 0.0f;
    for (int s = 1; s <= N / 2; s *= 2) {
        __syncthreads();
        int j = idx ^ s;
        float coeff = ((j < idx) ? 0.5f : -0.5f);
        temp += data[j] * coeff;
    }
    __syncthreads();

    // Out-of-bounds write
    data[idx + 1] = temp; // Change this line
}
