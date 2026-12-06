// task: Batched mapping of k-mer occurrences to reference coordinates (int, suffix array lookup)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   kmers: input k-mers as integers, sa: suffix array as int pointers, ref_coords: output reference coordinates as int pointers
// bounds: kmers and sa have same length N, ref_coords is allocated for at least N elements
// launch: gridDim.x * blockDim.x >= N

__device__ __forceinline__ int binary_search(int* arr, long long left, long long right, int key) {
    while (left <= right) {
        long long mid = left + (right - left) / 2;
        if (arr[mid] == key)
            return mid;
        else if (arr[mid] < key)
            left = mid + 1;
        else
            right = mid - 1;
    }
    return -1;
}

extern "C" __global__ void kernel_entry(int* kmers, int** sa, int* ref_coords, long long N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N)
        return;

    int kmer = kmers[idx];
    int* local_sa = sa[idx];
    __syncthreads();  // Missing syncthreads here
    int coord = binary_search(local_sa, 0, N - 1, kmer);

    ref_coords[idx] = coord;
}
