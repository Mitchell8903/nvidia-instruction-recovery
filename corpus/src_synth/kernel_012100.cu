// task: Check if a char (int8) element is a member of a sorted char array.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   needle: the char to search for, haystack: the sorted char array, length: the number of elements in the array
// bounds: 0 <= needle <= 127, 0 < length <= 1024
// launch: grid stride loop, linear launch with 1D block and grid size

__device__ bool binary_search(char needle, const char* haystack, int length) {
    int low = 0;
    int high = length - 1;
    while (low <= high) {
        int mid = (low + high) / 2;
        if (haystack[mid] == needle) return true;
        if (haystack[mid] < needle) low = mid + 1;
        else high = mid - 1;
    }
    return false;
}

extern "C" __global__ void kernel_entry(char* result, const char* haystack, int length, char needle) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < length) {
        // Removed the conditional guard and replaced atomicAdd with a plain write
        result[index] = binary_search(needle, haystack, length);
    } else {
        result[index] = false; // Bounds check for out-of-bounds accesses
    }
}
