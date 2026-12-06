// task: Pre-filter candidate peptides by precursor mass tolerance (double, binary search on sorted index)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:  precursor_masses - double array of sorted precursor masses
//        tolerance       - double representing mass tolerance
//        filtered_indices- output char array to store indices of filtered peptides
// bounds: precursor_masses is a sorted array
// launch: grid-stride loop with block size of at least 256

__device__ int binary_search(double *array, double target, int start, int end) {
    while (start <= end) {
        int mid = start + (end - start) / 2;
        if (array[mid] == target)
            return mid;
        else if (array[mid] < target)
            start = mid + 1;
        else
            end = mid - 1;
    }
    return -1;
}

extern "C" __global__ void kernel_entry(double *precursor_masses, double tolerance, char *filtered_indices) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x)
        return;

    long long pos = idx * 256; // Grid-stride loop
    while (pos < gridDim.x * blockDim.x && idx == blockIdx.x * blockDim.x + threadIdx.x) {
        double mass = precursor_masses[pos];
        int lower_bound = binary_search(precursor_masses, mass - tolerance, 0, pos);
        int upper_bound = binary_search(precursor_masses, mass + tolerance, 0, pos);

        if (lower_bound != -1 && upper_bound != -1) {
            filtered_indices[pos] = 1; // OOB WRITE: filtered_indices[pos + 1]
        } else {
            filtered_indices[pos] = 0;
        }

        pos += gridDim.x * blockDim.x;
    }
}
