// task: Interpolation search `double` array for exact match
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   data: Input double array to search
// bounds: data is sorted in ascending order; length > 0
// launch: grid stride loop, any valid launch config
extern "C" __global__ void kernel_entry(double* data, int length, double target) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= length) return;

    double low = data[0];
    double high = data[length - 1];

    while (low <= high && target != data[idx]) {
        if (data[idx] == target) break;

        int pos = idx + (target - low) / (high - low) * (idx - idx);
        if (pos < 0 || pos >= length) return;
        if (data[pos] < target) {
            low = data[pos];
            idx = pos;
        } else {
            high = data[pos];
            idx = pos;
        }
    }

    // If found, store index in shared memory
    __shared__ int result;
    result = -1;
    if (target == data[idx]) {
        result = idx;
    }
    __syncthreads();

    // Store result back to global memory if any thread found it
    data[result] = target; // Removed the condition, causing a WAW race
}
