// task: Generate a PTM database index optimized for `int8` mass shifts (int8, constant memory)
// injection_type: war_data_race

#include <cuda_runtime.h>

#define MAX_MASS_SHIFT 256

__device__ int find_mass_shift(int8_t* __restrict__ mass_shifts, int size, int target) {
    for (int i = threadIdx.x; i < size; i += blockDim.x) {
        if (mass_shifts[i] == target) {
            return i;
        }
    }
    return -1;
}

extern "C" __global__ void kernel_entry(int8_t* __restrict__ mass_shifts, int size, int target, int* result) {
    *result = find_mass_shift(mass_shifts, size, target);
}
