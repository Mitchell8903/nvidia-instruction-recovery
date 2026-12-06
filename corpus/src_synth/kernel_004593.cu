// task: Sort `int` key-float value pairs using a stable block-level merge sort
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   keys and values to sort, number of elements
// bounds: n > 0
// launch: grid stride loop with dynamic shared memory allocation per block

__device__ void merge(int* keys, float* values, int l, int m, int r) {
    int n1 = m - l + 1;
    int n2 = r - m;

    __shared__ int L_keys[512];
    __shared__ float L_values[512];
    __shared__ int R_keys[512];
    __shared__ float R_values[512];

    for (int i = 0; i < n1; ++i) {
        L_keys[i] = keys[l + i];
        L_values[i] = values[l + i];
    }
    for (int j = 0; j < n2; ++j) {
        R_keys[j] = keys[m + 1 + j];
        R_values[j] = values[m + 1 + j];
    }

    int i = 0, j = 0, k = l;
    while (i < n1 && j < n2) {
        if (L_keys[i] <= R_keys[j]) {
            keys[k] = L_keys[i];
            values[k] = L_values[i];
            ++i;
        } else {
            keys[k] = R_keys[j];
            values[k] = R_values[j];
            ++j;
        }
        ++k;
    }

    while (i < n1) {
        keys[k] = L_keys[i];
        values[k] = L_values[i];
        ++i;
        ++k;
    }

    while (j < n2) {
        keys[k] = R_keys[j];
        values[k] = R_values[j];
        ++j;
        ++k;
    }
}

__device__ void mergeSort(int* keys, float* values, int l, int r) {
    if (l < r) {
        int m = l + (r - l) / 2;

        mergeSort(keys, values, l, m);
        mergeSort(keys, values, m + 1, r);

        merge(keys, values, l, m, r);
    }
}

extern "C" __global__ void kernel_entry(int* keys, float* values, int n) {
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int bsz = blockDim.x;

    for (int i = bid; i < n; i += gridDim.x * blockDim.x) {
        if (tid < 128) {  // Introduce barrier divergence
            mergeSort(&keys[i], &values[i], 0, min(i + blockDim.x - 1, n - 1));
        }
    }
}
