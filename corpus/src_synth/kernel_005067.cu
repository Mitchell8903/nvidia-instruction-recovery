// task: Search `float` array for first `N` elements that meet a criteria, returning their indices
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   float* array - input array to search
//        int N         - number of elements to find
//        float threshold - threshold value for criteria
// bounds: array is non-empty, 0 < N <= length(array)
// launch: grid-stride loop, one thread per element

extern "C" __global__ void kernel_entry(float* array, int N, float threshold, int* indices) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // Missing synchronization barrier here
    if (array[idx] >= threshold) {
        indices[idx] = idx;
    } else {
        indices[idx] = -1; // Indicate not found
    }
}
