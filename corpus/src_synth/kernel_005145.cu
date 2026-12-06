// task: Search `float` array for first element that forms a specific pattern across `N` elements
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   arr - input float array; N - number of elements in arr; pattern - target pattern to search for
// bounds: 0 <= N
// launch: N >= 1, block size > 0
extern "C" __global__ void kernel_entry(float* arr, int N, float pattern) {
    const long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < N - 2) {
        if ((arr[index] == pattern) && (arr[index + 1] == pattern) && (arr[index + 2] == pattern)) {
            arr[index] = -999.0f; // Mark the start of the pattern
            for (int i = index + 1; i < N; ++i) {
                if ((arr[i] != pattern) && (arr[i - 1] == pattern)) {
                    arr[i - 1] = -999.0f; // Mark the end of the pattern
                    break;
                }
            }
        }
    }
}
