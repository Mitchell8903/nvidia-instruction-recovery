// task: Sort `int` array, then filter out outliers based on standard deviation
// injection_type: raw_data_race

// args:   arr: input int array, n: number of elements, mean: float pointer for output mean, stddev: float pointer for output stddev
// bounds: arr is not null, 0 < n <= max_elements, mean and stddev are valid pointers
// launch: grid-stride loop with full block occupancy

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* arr, int n, float* mean, float* stddev) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Compute mean
    extern __shared__ float shared_mean[];
    if (threadIdx.x == 0) {
        shared_mean[0] = arr[idx];
    }
    for (int s = blockDim.x / 2; s > 0; s /= 2) {
        if (threadIdx.x < s && idx + s < n) {
            shared_mean[0] += arr[idx + s];
        }
    }

    __syncthreads(); // Moved from here

    // Broadcast mean
    for (int i = 1; i < blockDim.x; ++i) {
        shared_mean[i % blockDim.x] = shared_mean[0];
    }
    __syncthreads();

    // Compute variance and stddev
    extern __shared__ float shared_var[];
    if (threadIdx.x == 0) {
        shared_var[0] = 0.0f;
    }
    for (int i = idx; i < n; i += blockDim.x * gridDim.x) {
        shared_var[0] += (arr[i] - shared_mean[0]) * (arr[i] - shared_mean[0]);
    }

    __syncthreads(); // Moved from here

    // Broadcast variance and stddev
    for (int i = 1; i < blockDim.x; ++i) {
        shared_var[i % blockDim.x] = shared_var[0];
    }
    __syncthreads();

    *mean = shared_mean[0] / n;
    *stddev = sqrtf(shared_var[0] / (n - 1));

    // Filter outliers
    if (idx < n) {
        float threshold = *mean + 2.0f * *stddev;
        arr[idx] = abs(arr[idx]) <= threshold ? arr[idx] : 0;
    }
}
