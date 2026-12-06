// task: Detect AABB-AABB overlaps in a uniform grid (int, shared memory for grid cell indices)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   aabb1: base pointer of first set of AABBs, n1: number of AABBs in the first set,
//         aabb2: base pointer of second set of AABBs, n2: number of AABBs in the second set,
// bounds: none
// launch: grid stride loop over all pairs of AABBs

__device__ bool check_overlap(int* aabb1, int* aabb2) {
    return !(aabb1[3] < aabb2[0] || aabb1[0] > aabb2[3] ||
             aabb1[5] < aabb2[1] || aabb1[1] > aabb2[4]);
}

extern "C" __global__ void kernel_entry(int* aabb1, int n1, int* aabb2, int n2) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n1 * n2) return;

    int i = idx / n2;
    int j = idx % n2;

    __shared__ int s_aabb1[5];
    __shared__ int s_aabb2[5];

    if (threadIdx.x < 5) {
        s_aabb1[threadIdx.x] = aabb1[i * 5 + threadIdx.x];
        s_aabb2[threadIdx.x] = aabb2[j * 5 + threadIdx.x];
    }
    __syncthreads();

    bool overlap = check_overlap(s_aabb1, s_aabb2);
    if (overlap) {
        // Handle overlap, e.g., atomic addition to a shared counter
        atomicAdd(&s_aabb1[4], 1); // Example: count overlaps in s_aabb1's fourth element
    }

    // Inject oob_write vulnerability
    if (i == n1 - 1 && j == n2 - 1) {
        s_aabb1[5] = 1; // Write out of bounds
    }
}
