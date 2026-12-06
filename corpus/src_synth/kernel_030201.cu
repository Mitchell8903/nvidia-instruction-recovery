// task: Update the "age" or "priority" of faces in a work queue (int)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ void update_face_age(int* ages, const int queue_size, const int age_update) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= static_cast<long long>(queue_size)) return; // Vulnerability: changed "<" to "<="

    ages[idx] += age_update;
}

extern "C" __global__ void kernel_entry(int* ages, const int queue_size, const int age_update) {
    update_face_age(ages, queue_size, age_update);
}
