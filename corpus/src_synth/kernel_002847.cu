// task: Sort active rays by intersection distance (int ray_indices, float dists, shared memory merge sort).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   ray_indices: input array of ray indices, dists: input array of distances, output: sorted ray indices and distances
// bounds: grid size should be equal to number of rays divided by block size, block size should be a power of 2 and less than or equal to the warp size
// launch: grid stride loop, each thread sorts its own segment of data

__device__ __forceinline__ void merge(int* arr1, float* arr2, int len, int l, int r) {
    int i = l;
    int j = r + 1;
    int k = 0;

    while (i <= r && j < len) {
        if (arr2[i] < arr2[j]) {
            arr1[k++] = arr1[i++];
        } else {
            arr1[k++] = arr1[j++];
        }
    }

    while (i <= r) {
        arr1[k++] = arr1[i++];
    }

    for (i = l, k = 0; i <= r; ++i, ++k) {
        arr1[i] = arr2[k];
    }
}

extern "C" __global__ void kernel_entry(int* ray_indices, float* dists, int n) {
    extern __shared__ int shared_indices[];
    extern __shared__ float shared_dists[];

    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int gsize = blockDim.x << 1;

    int start = bid * gsize + tid;
    if (start >= n) return;

    for (int i = tid; i < n; i += blockDim.x) {
        shared_indices[i] = ray_indices[i];
        shared_dists[i] = dists[i];
    }

    __syncthreads();

    int size = blockDim.x;
    while (size > 1) {
        if (tid < size / 2) {
            merge(shared_indices + bid * gsize, shared_dists + bid * gsize, n - start, tid, tid + size / 2);
        }
        __syncthreads();
        size >>= 1;
    }

    ray_indices[start] = shared_indices[bid * gsize]; // WAW race introduced here
    dists[start] = shared_dists[bid * gsize];     // WAW race introduced here
}
