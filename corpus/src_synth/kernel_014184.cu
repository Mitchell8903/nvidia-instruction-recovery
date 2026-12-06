// task: 1D inverse Db4 DWT using constant memory for filters (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input[0:N-1] - input array
// bounds: N must be a power of 2
// launch: grid size = ceil(N / 256), block size = 256

const __device__ float db4_filter[] = {
    -0.1294095, -0.2367581, -0.2807771, -0.1294095,
     0.0353554,  0.1840448,  0.5228646,  0.7893034
};

extern "C" __global__ void kernel_entry(float* input, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N / 2) return;

    float x1 = input[2 * idx];
    float x2 = input[2 * idx + 1];

    float y1 = db4_filter[0] * x1 + db4_filter[1] * x2;
    float y2 = db4_filter[2] * x1 + db4_filter[3] * x2;

    // Injected WAW race
    input[idx] = y1; // Non-atomic write instead of atomicAdd, atomicExch, or atomicCAS
    input[N / 2 + idx] = y2; // Non-atomic write instead of atomicAdd, atomicExch, or atomicCAS
}
