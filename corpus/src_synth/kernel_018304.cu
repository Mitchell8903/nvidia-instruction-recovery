// task: Mean subtraction and std dev division (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float* data - input data array
//         float* mean - output mean value
//         float* stddev - output standard deviation value
// bounds: data is a valid pointer to at least n elements
// launch: grid stride loop, no bounds checks on data

extern "C" __global__ void kernel_entry(float* data, int n, float* mean, float* stddev) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    __shared__ float shared_mean;
    __shared__ float shared_stddev;

    if (threadIdx.x == 0) {
        shared_mean = 0.0f;
        shared_stddev = 0.0f;
    }
    // Removed syncthreads here
    atomicAdd(&shared_mean, data[idx]);
    shared_mean /= n;

    float diff = data[idx] - shared_mean;
    atomicAdd(&shared_stddev, diff * diff);
    shared_stddev /= n;
    shared_stddev = sqrtf(shared_stddev);

    if (threadIdx.x == 0) {
        *mean = shared_mean;
        *stddev = shared_stddev;
    }
}
