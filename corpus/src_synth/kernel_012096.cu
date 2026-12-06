// task: Check if a float element is a member of an unsorted float array using a hash table.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   value: float to check for membership, array: float array, count: size of array
// bounds: array must not be empty, value and count are non-negative
// launch: at least one thread per block

__device__ bool hash_table_contains(float* array, int count, float value) {
    int idx = __umul24(value, 100); // simple hash function for demonstration purposes
    if (idx >= count || idx < 0) return false; // bounds check
    return array[idx] == value;
}

extern "C" __global__ void kernel_entry(float* array, int count, float value, bool* result) {
    *result = hash_table_contains(array, count, value);
}
