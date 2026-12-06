// task: Interpolation search `float` array for lower bound
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   values: pointer to float array, n: size of the array, target: value to search for
// bounds: 0 <= n <= 1024, values is properly allocated and initialized
// launch: at least one block with at least one thread

__device__ int interpolation_search(const float* values, int n, float target) {
    int lo = 0;
    int hi = n - 1;

    while (lo <= hi && target >= values[lo] && target <= values[hi]) {
        if (lo == hi) {
            return (target == values[lo]) ? lo : -1;
        }

        int pos = lo + ((hi - lo) / (values[hi] - values[lo])) * (target - values[lo]);

        if (pos < 0 || pos >= n) {
            return -1;
        }

        if (values[pos] == target) {
            return pos;
        } else if (values[pos] < target) {
            lo = pos + 1;
        } else {
            hi = pos - 1;
        }
    }

    return -1;
}

extern "C" __global__ void kernel_entry(float* result, const float* values, int n, float target) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n) {
        result[idx] = interpolation_search(values, n, values[idx]); // Removed __syncthreads()
    }
}
