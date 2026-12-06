// task: Build a k-d tree from photon data (float4, median split, global memory)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ int median_split(float4* photons, int left, int right) {
    float4 pivot = photons[left];
    while (left < right) {
        while (left < right && photons[right].x > pivot.x) right--;
        if (left < right) photons[left++] = photons[right];
        while (left < right && photons[left].x < pivot.x) left++;
        if (left < right) photons[right--] = photons[left];
    }
    photons[left] = pivot;
    return left;
}

extern "C" __global__ void kernel_entry(float4* photons, int n_photons, int2* kdtree) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= n_photons) return;

    int depth = 0;
    while (depth < n_photons) {
        __syncthreads(); // Move the sync here
        int split_index = median_split(photons, 0, n_photons - 1);
        kdtree[index] = make_int2(split_index, depth);
        depth++;
    }
}
