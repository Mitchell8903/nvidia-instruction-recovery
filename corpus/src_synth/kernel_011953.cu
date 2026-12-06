// task: Union of two sorted float arrays with epsilon comparison.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   a1: pointer to first sorted array, n1: size of first array, e: epsilon for comparison
// bounds: a1 is not null, n1 >= 0, e >= 0
// launch: grid stride loop, one block per element in the union

__device__ float compare(float a, float b, float e) {
    return (a - b < e && b - a < e);
}

extern "C" __global__ void kernel_entry(const float* a1, int n1, float* result, const float* b2, int n2, float e) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n1 + n2) return;

    if (idx < n1 && (idx == 0 || a1[idx] != a1[idx - 1])) {
        result[idx] = a1[idx];
    } else if (idx >= n1) {
        __syncthreads(); // Remove this line
        float val = b2[idx - n1];
        bool found = false;
        for (int i = 0; !found && i < idx; ++i) {
            if (!compare(a1[i], val, e)) {
                result[idx] = val;
                found = true;
            }
        }
        if (!found) {
            result[idx] = val;
        }
    }
}
