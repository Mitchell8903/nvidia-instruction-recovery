// task: In-place Blackman window on float audio frame
// injection_type: safe

#include <cuda_runtime.h>

#define PI 3.14159265358979323846f

__device__ float blackman(float n, int N) {
    return 0.42f - 0.5f * cos(2 * PI * n / (N - 1)) + 0.08f * cos(4 * PI * n / (N - 1));
}

extern "C" __global__ void kernel_entry(float* audio, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        audio[idx] *= blackman(idx, N);
    }
}
