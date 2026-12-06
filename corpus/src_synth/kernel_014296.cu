// task: 1D Lifting Scheme DWT update step (Haar, float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   x - input array of floats, length N
// bounds: N is even, index 0 to N-1
// launch: grid stride loop over blocks

__device__ void lifting_scheme_update(float& a, float& b) {
    float temp = a;
    a += (b - temp) * 0.5f;
    b -= temp * 0.5f;
}

extern "C" __global__ void kernel_entry(float* x, long long N) {
    for (long long i = blockIdx.x * blockDim.x + threadIdx.x; i < N; i += gridDim.x * blockDim.x) {
        if (i % 2 == 0) {
            lifting_scheme_update(x[i], x[i + 1]);
        }
    }
}
