// task: GMM-EM: Accumulate partial outer products for float covariance updates in shared memory
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   x (input data points, float*), n (number of points, int), d (dimensionality, int)
// bounds: n >= 0, d >= 0
// launch: grid-stride loop over all points

__device__ void update_covariance(float* x, int n, int d) {
    extern __shared__ float shared_data[];

    int idx = threadIdx.x;
    int stride = blockDim.x;

    for (int i = idx; i < n * d; i += stride) {
        shared_data[i] = 0.0f;
    }

    __syncthreads();

    for (int i = idx; i < n * d; i += stride) {
        float value = x[i];
        // Remove the if (threadIdx.x == 0) guard
        shared_data[i] = value * value; // WAW race here
    }

    __syncthreads();

    int offset = blockDim.x / 2;
    while (offset > 0) {
        if (idx < offset) {
            for (int i = idx; i < n * d; i += stride) {
                shared_data[i] += shared_data[i + offset];
            }
        }
        __syncthreads();
        offset /= 2;
    }

    if (idx == 0) {
        for (int i = 0; i < n * d; i++) {
            x[i] = shared_data[i];
        }
    }
}

extern "C" __global__ void kernel_entry(float* x, int n, int d) {
    update_covariance(x, n, d);
}
