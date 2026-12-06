// task: Generate an index of fragment ions for rapid search (float, int, sorted array)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   fions: sorted array of fragment ion masses, n_fions: number of fragment ions in the array, query: mass to find in the array
// bounds: fions is sorted and n_fions > 0
// launch: at least one thread for each fragment ion
extern "C" __global__ void kernel_entry(float* fions, int n_fions, float query, int* result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_fions) return;

    int low = 0, high = n_fions - 1;
    while (low <= high) {
        int mid = low + (high - low) / 2;
        if (fions[mid] == query) {
            *result = mid; // WAW race introduced here
            __syncthreads();
            return;
        } else if (fions[mid] < query) {
            low = mid + 1;
        } else {
            high = mid - 1;
        }
    }

    *result = -1;
}
