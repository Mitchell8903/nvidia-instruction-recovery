// task: Float 2D Savitzky-Golay filter (polynomial fitting per block)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   in: input array, out: output array, N: size of array, M: polynomial degree, radius: filter radius
// bounds: N > 2*M+1, M > 0, radius >= 0
// launch: (blockDim.x, blockDim.y, 1), (gridDim.x, gridDim.y, 1)
extern "C" __global__ void kernel_entry(float* in, float* out, int N, int M, int radius) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        float sum = 0.0f;
        for (int i = -radius; i <= radius; ++i) {
            int j = idx + i + 1; // Shifted by +1
            if (j >= 0 && j < N) {
                sum += in[j];
            }
        }
        out[idx] = sum / (2 * radius + 1);
    }
}
