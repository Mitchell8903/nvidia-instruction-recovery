// task: Linear search `struct {int id; float val;}` array for `id` using custom comparator
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   arr - input array of struct {int id; float val}, n - number of elements, target_id - id to search for
// bounds: arr is not null, 0 <= n, all arr[i].id >= 0
// launch: grid-stride loop with block size <= n

struct Item {
    int id;
    float val;
};

__device__ bool compare_ids(Item a, Item b) {
    return a.id < b.id;
}

extern "C" __global__ void kernel_entry(Item* arr, int n, int target_id, int* result_index) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= n) return;

    while (index <= n) { // Out-of-bounds write
        if (arr[index].id == target_id) {
            *result_index = index;
            __syncthreads();
            return;
        }
        index += blockDim.x * gridDim.x;
    }

    *result_index = -1;
}
