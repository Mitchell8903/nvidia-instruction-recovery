// task: Membership test for a `float2` in a sorted array of `float2` with epsilon comparison.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   arr: sorted array of float2, eps: epsilon value for comparison, target: target float2 to test, result: output index if found, not_found_val: value to set if not found
// bounds: arr must be sorted by x and y in ascending order. eps > 0. target is a single point.
// launch: grid-stride loop, block size 1 or greater

__device__ float2 sub(float2 a, float2 b) {
    return make_float2(a.x - b.x, a.y - b.y);
}

__device__ float dot(float2 a, float2 b) {
    return a.x * b.x + a.y * b.y;
}

__device__ float norm(float2 a) {
    return sqrtf(dot(a, a));
}

__device__ bool within_eps(float2 a, float2 b, float eps) {
    return norm(sub(a, b)) < eps;
}

extern "C" __global__ void kernel_entry(const float2* arr, int n, float eps, const float2& target, int* result, int not_found_val) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n) {  // Change this line to introduce OOB write
        float2 current = arr[idx];
        if (within_eps(current, target, eps)) {
            *result = static_cast<int>(idx);
            return;
        }
    }

    *result = not_found_val;  // Ensure the output is set even for invalid indices
}
