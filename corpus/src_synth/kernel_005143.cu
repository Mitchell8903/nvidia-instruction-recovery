// task: Search `float` array for first element that matches specific characteristics stored in a structure
// injection_type: safe

#include <cuda_runtime.h>

// args:   float* arr - input array to search
//        int size - number of elements in arr
//        float target - value to match
// bounds: arr is not null, size > 0
// launch: grid-stride loop, one thread per element

struct MatchCriteria {
    float target;
};

extern "C" __global__ void kernel_entry(float* arr, int size, MatchCriteria criteria) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= static_cast<long long>(size)) return;

    if (arr[idx] == criteria.target) {
        // Perform any necessary post-match operations here
    }
}
