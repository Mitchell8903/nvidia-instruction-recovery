// task: Generate normal float numbers (Box-Muller) to add synthetic noise to sensor data.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   r1: input uniform random number, r2: input uniform random number, out: output normal distribution number
// bounds: r1 and r2 are in [0, 1), out can be any float
// launch: grid stride loop, r1 and r2 must be independent across threads
__device__ float box_muller(float r1, float r2) {
    const float pi = 3.141592653589793f;
    float u1 = fmin(1.0f, r1);
    float u2 = fmin(1.0f, r2);
    float z0 = sqrt(-2.0f * log(u1)) * cos(2.0f * pi * u2);
    return z0;
}

extern "C" __global__ void kernel_entry(float* out, const float* r1, const float* r2, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(N)) {
        out[idx] = box_muller(r1[idx], r2[idx]);  // Missing __syncthreads()
    }
}
