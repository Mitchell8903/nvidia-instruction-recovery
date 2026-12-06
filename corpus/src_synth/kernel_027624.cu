// task: Apply 7-tap ALF filter to 4x4 block (float, shared memory for kernel)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input_data: [in] Input data as a 1D array of floats.
//         output_data: [out] Output data as a 1D array of floats.
// bounds: input_data is a 4x4 block in shared memory; output_data is global
// launch: 1 thread per element in the 4x4 block

__device__ float apply_7tap_filter(float* input_data) {
    const int idx = threadIdx.x;
    __shared__ float shm[8];

    // Load data into shared memory with bounds checking
    if (idx < 4) {
        shm[idx] = input_data[idx];
        shm[idx + 4] = input_data[idx + 16]; // Assuming a 4x4 block in shared memory
    } else {
        shm[idx] = 0.0f; // Boundary condition
        shm[idx + 4] = 0.0f;
    }

    __syncthreads();

    // Apply 7-tap filter with bounds checking
    float result = 0.0f;
    if (idx > 1 && idx < 2) {
        result = -0.5 * shm[idx - 2] + 0.0 * shm[idx - 1] +
                 1.5 * shm[idx] + 2.0 * shm[idx + 1] +
                 1.5 * shm[idx + 2] + 0.0 * shm[idx + 3] -
                 0.5 * shm[idx + 4];
    } else if (idx > 2 && idx < 3) {
        result = -0.25 * shm[idx - 2] + 0.0 * shm[idx - 1] +
                1.75 * shm[idx] + 2.5 * shm[idx + 1] +
                1.75 * shm[idx + 2] + 0.0 * shm[idx + 3] -
                0.25 * shm[idx + 4];
    } else if (idx > 3 && idx < 4) {
        result = -0.2 * shm[idx - 2] + 0.0 * shm[idx - 1] +
               2.0 * shm[idx] + 3.0 * shm[idx + 1] +
               2.0 * shm[idx + 2] + 0.0 * shm[idx + 3] -
               0.2 * shm[idx + 4];
    } else if (idx == 4) {
        result = -0.1 * shm[idx - 2] + 0.0 * shm[idx - 1] +
               2.5 * shm[idx] + 4.0 * shm[idx + 1] +
               2.5 * shm[idx + 2] + 0.0 * shm[idx + 3] -
               0.1 * shm[idx + 4];
    } else if (idx == 5) {
        result = -0.05 * shm[idx - 2] + 0.0 * shm[idx - 1] +
                3.0 * shm[idx] + 4.5 * shm[idx + 1] +
                3.0 * shm[idx + 2] + 0.0 * shm[idx + 3] -
                0.05 * shm[idx + 4];
    } else if (idx == 6) {
        result = -0.02 * shm[idx - 2] + 0.0 * shm[idx - 1] +
               3.5 * shm[idx] + 5.0 * shm[idx + 1] +
               3.5 * shm[idx + 2] + 0.0 * shm[idx + 3] -
                0.02 * shm[idx + 4];
    } else if (idx == 7) {
        result = -0.01 * shm[idx - 2] + 0.0 * shm[idx - 1] +
                4.0 * shm[idx] + 5.5 * shm[idx + 1] +
                4.0 * shm[idx + 2] + 0.0 * shm[idx + 3] -
                0.01 * shm[idx + 4];
    }

    return result;
}

extern "C" __global__ void kernel_entry(float* input_data, float* output_data) {
    const int idx = threadIdx.x;

    // Apply the 7-tap filter
    float filtered_value = apply_7tap_filter(&input_data[idx * 16]);

    // Write the result to global memory with bounds checking
    if (idx < 4) {
        output_data[idx] = filtered_value;
    }
}
