// task: Check if an int element is a member of multiple sorted int arrays (batched).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   el - the integer to check for membership
//         arr1 - pointer to the first sorted array
//         arr2 - pointer to the second sorted array
//         n1 - number of elements in the first array
//         n2 - number of elements in the second array
// bounds: el is an int, arr1 and arr2 are sorted arrays, n1 and n2 are non-negative
// launch: grid-stride loop over unique pairs (el, [arr1[0:n1], arr2[0:n2]])

__device__ bool binary_search(int* arr, int left, int right, int el) {
    while (left <= right) {
        int mid = left + (right - left) / 2;
        if (arr[mid] == el) return true;
        if (arr[mid] < el) left = mid + 1;
        else right = mid - 1;
    }
    return false;
}

extern "C" __global__ void kernel_entry(int el, int* arr1, int n1, int* arr2, int n2) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= n1 || idx >= n2) return; // bounds check

    bool exists_in_arr1 = binary_search(arr1, 0, n1 - 1, el);
    bool exists_in_arr2 = binary_search(arr2, 0, n2 - 1, el);

    if (exists_in_arr1 && exists_in_arr2) {
        // Perform desired action if el is a member of both arrays
    }
}
