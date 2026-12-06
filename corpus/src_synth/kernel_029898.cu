// task: Remap 2D Voronoi site IDs to a continuous range (int, using shared memory sort).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   sites: Input array of Voronoi site IDs, size is [gridDim.x * blockDim.x]
// bounds: sites are unique and within [0, gridDim.x * blockDim.x - 1]
// launch: each thread processes one element

__device__ int partition(int* arr, int low, int high) {
    int pivot = arr[high];
    int i = (low - 1);
    for (int j = low; j <= high - 1; j++) {
        if (arr[j] < pivot) {
            i++;
            int temp = arr[i];
            arr[i] = arr[j];
            arr[j] = temp;
        }
    }
    int temp = arr[i + 1];  // out-of-bounds write here
    arr[i + 1] = arr[high];
    arr[high] = temp;
    return (i + 1);
}

__device__ void quickSort(int* arr, int low, int high) {
    if (low < high) {
        int pi = partition(arr, low, high);
        __syncthreads();
        quickSort(arr, low, pi - 1);
        __syncthreads();
        quickSort(arr, pi + 1, high);
    }
}

extern "C" __global__ void kernel_entry(int* sites) {
    int tid = threadIdx.x;
    int grid_size = gridDim.x * blockDim.x;
    
    // Allocate shared memory
    extern __shared__ int shared_sites[];
    shared_sites[tid] = sites[tid];
    __syncthreads();
    
    quickSort(shared_sites, 0, grid_size - 1);
    __syncthreads();
    
    if (tid == 0) {
        for (int i = 0; i < grid_size; i++) {
            sites[i] = shared_sites[i];
        }
    }
}
