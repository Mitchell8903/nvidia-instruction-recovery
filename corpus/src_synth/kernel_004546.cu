// task: Segmented sort for an array of floats with variable-length segments (Merge)
// injection_type: safe

#include <cuda_runtime.h>

// args:   arr - input/output array of floats
// bounds: arr is at least segment_sizes[0] + ... + segment_sizes[n-1] elements long
// launch: grid size (n), block size (1)
extern "C" __global__ void kernel_entry(float* arr, const int* segment_sizes, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    int start = 0;
    for (int i = 0; i < n; ++i) {
        if (idx < segment_sizes[i]) {
            int l = idx;
            int r = idx + 1;
            while (r < segment_sizes[i] && arr[l] > arr[r]) {
                float temp = arr[l];
                arr[l] = arr[r];
                arr[r] = temp;
                ++l;
                ++r;
            }
            break;
        }
        start += segment_sizes[i];
    }
}
