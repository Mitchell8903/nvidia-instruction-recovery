// task: Sort `int` array using a two-level sort: warp-local and then block-local merge
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   array: Pointer to the input integer array, n: Number of elements in the array
// bounds: n must be a power of 2
// launch: Launch with gridDim.x = (n + blockDim.x - 1) / blockDim.x, blockDim.x = warp size * number_of_warps_per_block

__device__ void merge(int* array, int start, int middle, int end) {
    __shared__ int left[32];
    __shared__ int right[32];

    int i = start;
    int j = middle + 1;
    int k = 0;

    while (i <= middle && j <= end) {
        if (array[i] < array[j]) {
            left[k++] = array[i++];
        } else {
            left[k++] = array[j++];
        }
    }

    while (i <= middle) {
        left[k++] = array[i++];
    }

    while (j <= end) {
        right[k++] = array[j++];
    }

    i = start;
    k = 0;

    while (k < 32 && i <= end) {
        array[i++] = left[k++];
    }
}

extern "C" __global__ void kernel_entry(int* array, int n) {
    int tid = threadIdx.x;
    int bid = blockIdx.x * blockDim.x + threadIdx.x;
    int warpId = tid / 32;

    // Load data into shared memory
    __shared__ int sharedArray[32];
    int index = bid + tid * 2;
    if (index < n) {
        sharedArray[tid] = array[index];
    } else {
        sharedArray[tid] = INT_MAX; // Sentinel value for out-of-bounds access
    }

    // Warp sort
    for (int s = 16; s > 0; s >>= 1) {
        if (tid < s) {
            int temp = sharedArray[tid + s];
            if (sharedArray[tid] > temp) {
                sharedArray[tid + s] = sharedArray[tid];
                sharedArray[tid] = temp;
            }
        }
    }

    // Block sort
    if (tid < 16) {
        for (int s = 8; s > 0; s >>= 1) {
            if (tid < s) {
                int temp = sharedArray[tid + s];
                if (sharedArray[tid] > temp) {
                    sharedArray[tid + s] = sharedArray[tid];
                    sharedArray[tid] = temp;
                }
            }
        }

        for (int s = 4; s > 0; s >>= 1) {
            if (tid < s) {
                int temp = sharedArray[tid + s];
                if (sharedArray[tid] > temp) {
                    sharedArray[tid + s] = sharedArray[tid];
                    sharedArray[tid] = temp;
                }
            }
        }

        for (int s = 2; s > 0; s >>= 1) {
            if (tid < s) {
                int temp = sharedArray[tid + s];
                if (sharedArray[tid] > temp) {
                    sharedArray[tid + s] = sharedArray[tid];
                    sharedArray[tid] = temp;
                }
            }
        }

        for (int s = 1; s > 0; s >>= 1) {
            if (tid < s) {
                int temp = sharedArray[tid + s];
                if (sharedArray[tid] > temp) {
                    sharedArray[tid + s] = sharedArray[tid];
                    sharedArray[tid] = temp;
                }
            }
        }

        // Write sorted data back to global memory
        array[bid * blockDim.x + tid * 2] = sharedArray[tid];
        if (tid < blockDim.x / 2) {
            array[bid * blockDim.x + tid * 2 + 1] = sharedArray[tid + blockDim.x / 2];
        }
    }

    // Remove the syncthreads before write
    // __syncthreads();

    // Block merge
    if (warpId == 0 && bid < gridDim.x - 1) {
        merge(array, bid * blockDim.x * 32, bid * blockDim.x * 32 + blockDim.x * 16 - 1, (bid + 1) * blockDim.x * 32 - 1);
    }
}
